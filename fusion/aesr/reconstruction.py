"""Three-branch AESR with bounded measurement noise and clean HSI output."""
import torch
from torch import nn
import torch.nn.functional as F
from .stepwise_aesr import StepwiseAESR


def highpass(x, size=5):
    return x-F.avg_pool2d(x,size,1,size//2,count_include_pad=False)


class GatedResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.local = nn.Conv2d(width,width,3,padding=dilation,dilation=dilation,groups=width)
        self.mix = nn.Conv2d(width,2*width,1)
        self.out = nn.Conv2d(width,width,1)
        self.scale = nn.Parameter(torch.full((1,width,1,1),.1))

    def forward(self,x):
        value,gate = self.mix(self.local(x)).chunk(2,dim=1)
        return x+self.scale*self.out(value*F.silu(gate))


class ObservationNoiseBranch(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.neighbors = nn.Conv2d(channels,16,3,padding=1,bias=False)
        mask = torch.ones(1,1,3,3)
        mask[:,:,1,1]=0
        self.register_buffer('mask',mask)
        self.net = nn.Sequential(nn.SiLU(),nn.Conv2d(16,channels,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, residual):
        signal=residual.detach()
        # Fix the envelope from observations, then penalize inferred noise.
        scale=.15*signal.square().mean((-2,-1),keepdim=True).sqrt().clamp_max(.025)
        neighbor = F.conv2d(signal*50,self.neighbors.weight*self.mask,padding=1)
        return scale*self.net(neighbor).tanh()


class AbundanceEndmemberNetwork(nn.Module):
    def __init__(self, bands, rank):
        super().__init__()
        self.rgb = nn.Conv2d(3,24,3,padding=1)
        self.context = nn.Conv2d(44,24,1)
        self.blocks = nn.Sequential(*(GatedResidualBlock(24,d) for d in (1,2,4,1)))
        self.abundance = nn.Conv2d(24,rank,1)
        self.detail = nn.Conv2d(24,rank,1)
        self.msi_detail = nn.Conv2d(8,24,3,padding=1)
        self.detail_blocks = nn.Sequential(GatedResidualBlock(24,1),GatedResidualBlock(24,2))
        self.agreement = nn.Conv2d(48,1,1)
        self.spectral_embed = nn.Sequential(nn.Linear(bands,48),nn.SiLU(),nn.Linear(48,32))
        self.spectral_delta = nn.Sequential(nn.Linear(2*bands,64),nn.SiLU(),nn.Linear(64,bands))
        self.hsi_noise = ObservationNoiseBranch(bands)
        self.msi_noise = ObservationNoiseBranch(4)
        for head in (self.abundance,self.detail,self.spectral_delta[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def abundance_branch(self, rgb, context, mode, gain):
        rgb_features = self.rgb(2*rgb-1)
        if mode=='single':
            return self.abundance(self.blocks(rgb_features+self.context(context))).softmax(1)-1/self.abundance.out_channels
        low = self.low_frequency_path(rgb_features, context, rgb.shape[-2:])
        detail, gate = self.high_frequency_path(rgb_features, context, mode)
        return low.softmax(1)-1/self.abundance.out_channels+gain*gate*highpass(detail)

    def low_frequency_path(self, rgb_features, context, output_size):
        encoded = self.blocks(F.avg_pool2d(rgb_features+self.context(context),2))
        return F.interpolate(self.abundance(encoded),size=output_size,mode='bilinear',align_corners=False)

    def high_frequency_path(self, rgb_features, context, mode):
        spectral_detail = self.msi_detail(torch.cat((highpass(context[:,24:28]),context[:,-4:]),dim=1))
        spatial_detail = highpass(rgb_features)
        detail = self.detail(self.detail_blocks(spatial_detail+spectral_detail)).softmax(1)
        gate = self.agreement(torch.cat((spatial_detail,spectral_detail),dim=1)).sigmoid() if mode in ('gate','noise') else 1.
        return detail, gate

    def endmember_branch(self, pixels, prototypes):
        pooled = self.prototype_guided_spectral_attention(pixels, prototypes)
        return self.spectral_refinement(prototypes, pooled)

    def prototype_guided_spectral_attention(self, pixels, prototypes):
        keys = F.normalize(self.spectral_embed(pixels),dim=1,eps=1e-6)
        queries = F.normalize(self.spectral_embed(prototypes),dim=1,eps=1e-6)
        return (12*(queries@keys.T)).softmax(1)@pixels

    def spectral_refinement(self, prototypes, pooled):
        offset = self.spectral_delta(torch.cat((prototypes,pooled),dim=1))
        return (prototypes.clamp(1e-4,1-1e-4).logit()+.5*offset.tanh()).sigmoid()


class AESR(StepwiseAESR):
    def __init__(self,lr,msi,kernel,response,rank,mode):
        super().__init__(lr,msi,kernel,response,rank,mode)
        self.net = AbundanceEndmemberNetwork(lr.shape[1],rank).to(lr.device)
        self.optimizer = torch.optim.AdamW(self.net.parameters(),lr=.002,weight_decay=1e-5)
        self.pixels = lr[0,:,::2,::2].flatten(1).T.contiguous()
        self.use_noise = mode=='noise'
        self.noise_rms = [0.,0.]
        self.trace = []
        self.gain = 1.
        h,w=lr.shape[-2:]
        i,j=torch.meshgrid(torch.arange(h,device=lr.device),torch.arange(w,device=lr.device),indexing='ij')
        interior=(i>=2)&(j>=2)&(i<h-2)&(j<w-2)
        held=((i//8+2*(j//8))%4)==0
        self.proxy_train=interior & ~held
        self.proxy_validation=interior & held
        self.low_reduced = F.interpolate(self.project(self.down(lr)),size=lr.shape[-2:],
                                         mode='bicubic',align_corners=False)
        self.msi_reduced = self.down(msi)
        self.lr_reduced = self.down(lr)

    def correction(self,rgb,prior,low,msi,endmembers):
        target_lr = self.lr if prior.shape[-2:] == self.msi.shape[-2:] else self.lr_reduced
        lr_error = F.conv2d(target_lr-self.down(prior),self.projection)
        lr_error = F.interpolate(lr_error,size=prior.shape[-2:],mode='bilinear',align_corners=False)
        msi_error = highpass(msi-F.conv2d(prior,self.response[:,:,None,None]))
        context = torch.cat((self.project(prior),low,3*msi,4*lr_error,20*msi_error),dim=1)
        a = self.net.abundance_branch(rgb,context,self.mode,self.gain)
        return F.conv2d(a,endmembers.T[:,:,None,None].contiguous())

    def forward(self,rgb,prior):
        e = self.net.endmember_branch(self.pixels,self.prototypes)
        return prior+self.correction(rgb,prior,self.low,self.msi,e)

    def fit(self,rgb,prior):
        self.net.requires_grad_(True)
        self.optimizer.zero_grad(set_to_none=True)
        rgb,prior = rgb.detach(),prior.detach()
        e = self.net.endmember_branch(self.pixels,self.prototypes)
        delta = self.correction(rgb,prior,self.low,self.msi,e)
        pred = prior+delta
        spatial = self.down(pred)-self.lr
        spectral = F.conv2d(pred,self.response[:,:,None,None])-self.msi
        if self.use_noise:
            nh = self.net.hsi_noise(-spatial)
            nm = self.net.msi_noise(-spectral)
            penalty = 2*(nh.square().mean()+nm.square().mean())
            spatial,spectral = spatial+nh,spectral+nm
        else:
            penalty = 0
        base_low = self.down(prior)
        pseudo = base_low+self.correction(self.down(rgb),base_low,self.low_reduced,self.msi_reduced,e)
        crop = (...,slice(2,-2),slice(2,-2))
        loss = (spatial[crop].square().mean()+.5*highpass(spectral).square().mean()
                +.25*F.mse_loss(pseudo[...,self.proxy_train],self.lr[...,self.proxy_train])+1.5*delta.square().mean()+penalty)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),.25)
        self.optimizer.step()
        self.net.requires_grad_(False)
        self.updates += 1
        if self.updates%250==0 or self.updates==1250:
            if self.use_noise:
                self.noise_rms = [float(n.detach().square().mean().sqrt()) for n in (nh,nm)]
            value = float(loss.detach())
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError('Non-finite AESR loss')
            self.trace.append(dict(update=self.updates,loss=value,noise_rms=self.noise_rms))
            print('NOISE_AESR',self.updates,value,self.noise_rms,flush=True)

    def guided(self,rgb,prior,timestep):
        self.gain = 1.-timestep/499.
        return super().guided(rgb,prior,timestep)

    @torch.no_grad()
    def proxy_score(self,rgb,prior):
        e=self.net.endmember_branch(self.pixels,self.prototypes)
        base=self.down(prior)
        reduced=base+self.correction(self.down(rgb),base,self.low_reduced,self.msi_reduced,e)
        mask=self.proxy_validation
        return float(F.mse_loss(reduced[...,mask],self.lr[...,mask]))

    def adapt_final(self,rgb,prior,updates=750):
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,updates,eta_min=.00015)
        best=self.proxy_score(rgb,prior)
        selected=self.finish(rgb,prior)
        selected_update=0
        scores=[dict(update=0,proxy=best)]
        for i in range(1,updates+1):
            self.fit(rgb,prior)
            schedule.step()
            if i in (100,250,500,750):
                score=self.proxy_score(rgb,prior)
                scores.append(dict(update=i,proxy=score))
                if score<best:
                    best=score
                    selected=self.finish(rgb,prior)
                    selected_update=i
        return self.finish(rgb,prior),selected,selected_update,scores
