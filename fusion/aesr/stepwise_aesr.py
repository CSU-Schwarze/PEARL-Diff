"""Scene-specific AESR decoded at each reverse-diffusion step."""
import torch
from torch import nn
import torch.nn.functional as F
from .sample_aesr import SampleAESR


class StepwiseAESR:
    def __init__(self, lr, msi, kernel, response, rank, mode):
        self.lr, self.msi = lr.detach(), msi.detach()
        self.kernel, self.response = kernel.detach(), response.detach()
        self.rank, self.mode = rank, mode
        self.calls = self.updates = 0
        pixels = self.lr[0].flatten(1).T
        center = pixels.mean(0)
        basis = torch.linalg.svd(pixels-center, full_matrices=False).Vh[:12]
        spread = ((pixels-center)@basis.T).std(0).clamp_min(.008)
        self.projection = (basis/spread[:,None])[:,:,None,None].contiguous()
        self.center = center[None,:,None,None]
        distance = torch.full_like(pixels[:,0], float('inf'))
        index = ((pixels-center)**2).sum(1).argmax()
        prototypes = []
        for _ in range(rank):
            prototype = pixels[index]
            prototypes.append(prototype)
            distance = torch.minimum(distance, (pixels-prototype).square().mean(1))
            index = distance.argmax()
        self.prototypes = torch.stack(prototypes)
        self.low = F.interpolate(self.project(lr), size=msi.shape[-2:],
                                 mode='bicubic', align_corners=False)
        self.net = SampleAESR(lr.shape[1], rank, 31).to(lr.device)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=.0015, weight_decay=1e-5)

    def project(self, image):
        return F.conv2d(image-self.center, self.projection)

    def down(self, image):
        size = self.kernel.shape[-1]
        weight = self.kernel.reshape(1,1,size,size).expand(image.shape[1],1,-1,-1).contiguous()
        return F.conv2d(F.pad(image,(size//2,)*4,mode='reflect'),weight,
                        stride=4,groups=image.shape[1])

    def forward(self, rgb, prior):
        features = torch.cat((self.project(prior), self.low, 3*self.msi, 2*rgb-1),dim=1)
        a = self.net.abundances(features)
        e = self.net.endmembers(self.lr, self.prototypes)
        if self.mode == 'pure':
            return F.conv2d(a,e.T[:,:,None,None].contiguous())
        correction = F.conv2d(a-1/self.rank,e.T[:,:,None,None].contiguous())
        return prior + correction

    def fit(self, rgb, prior):
        self.net.requires_grad_(True)
        self.optimizer.zero_grad(set_to_none=True)
        pred = self.forward(rgb.detach(), prior.detach())
        spatial = self.down(pred)
        spectral = F.conv2d(pred,self.response[:,:,None,None])-self.msi
        high = spectral-F.avg_pool2d(spectral,5,1,2,count_include_pad=False)
        hsi = F.mse_loss(spatial[...,2:-2,2:-2],self.lr[...,2:-2,2:-2])
        anchor = F.mse_loss(pred,prior.detach())
        loss = hsi + .5*high.square().mean() + 1.5*anchor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), .25)
        self.optimizer.step()
        self.net.requires_grad_(False)
        self.updates += 1

    def guided(self, rgb, prior, timestep):
        self.fit(rgb, prior)
        self.calls += 1
        decoded = self.forward(rgb,prior)
        if self.mode == 'pure':
            return decoded
        # A small coupling preserves the established guidance scale while
        # the scene-specific module adapts to the changing RGB estimate.
        return prior + .2*(decoded-prior)

    @torch.no_grad()
    def finish(self, rgb, prior):
        return self.forward(rgb,prior).clamp(0,1)
