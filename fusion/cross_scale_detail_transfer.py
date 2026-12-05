"""Learn a cross-band detail map from the two observations at the LR scale."""
import torch
import torch.nn.functional as F


def highpass(image, size):
    return image - F.avg_pool2d(image, size, 1, size//2, count_include_pad=False)


def local_map(predictors, target, valid, window):
    """Fit a weighted ridge map at each LR location."""
    _, m, h, w = predictors.shape
    c = target.shape[1]
    def pool(x):
        return F.avg_pool2d(x,window,1,window//2,count_include_pad=False)
    count = pool(valid).clamp_min(1e-6)
    cross = pool((predictors[:,:,None]*target[:,None]).flatten(1,2)*valid)/count
    cov = pool((predictors[:,:,None]*predictors[:,None]).flatten(1,2)*valid)/count
    cov = cov.reshape(1,m,m,h,w).permute(0,3,4,1,2)
    cross = cross.reshape(1,m,c,h,w).permute(0,3,4,1,2)
    power = cov.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None]
    ridge = (power*.035+1e-6)*torch.eye(m,device=predictors.device)
    coeff = torch.linalg.solve(cov+ridge,cross)
    return coeff.permute(0,3,4,1,2).contiguous()


def predict(coeff, features):
    return (coeff*features[:,:,None]).sum(1)


@torch.no_grad()
def cross_scale_local_detail_transfer(lr, msi, prior, kernel, valid_shape):
    """Use the original blind kernel. Fit spectral transport on aligned observations."""
    radius = kernel.shape[-1]//2
    weight = kernel[None,None].expand(msi.shape[1],1,-1,-1).contiguous()
    padded = F.pad(msi, (radius,) * 4, mode='reflect')
    low_msi = F.conv2d(padded, weight, stride=4, groups=msi.shape[1])
    if low_msi.shape[-2:] != lr.shape[-2:]:
        raise ValueError('Observation scale mismatch')
    h,w = lr.shape[-2:]
    iy,ix = torch.meshgrid(torch.arange(h,device=lr.device),torch.arange(w,device=lr.device),indexing='ij')
    valid = (iy>=3)&(ix>=3)&(iy<valid_shape[0]//4-3)&(ix<valid_shape[1]//4-3)
    validation = valid & (((iy//8+ix//8)%2)==0)
    train = valid & ~validation
    valid = valid[None,None].float()
    train = train[None,None].float()
    diagnostic = []
    changes = []
    for size in (5,9):
        g = highpass(low_msi,size)
        target = highpass(lr,size)
        denominator = target[...,validation].square().mean().clamp_min(1e-12)
        candidates = []
        for window in (13,25):
            coeff = local_map(g,target,train,window)
            error = (predict(coeff,g)-target)[...,validation].square().mean()/denominator
            candidates.append((float(error),window))
        error,window = min(candidates)
        # A poorly predicted LR band should contribute less detail at HR.
        coef_val = local_map(g,target,train,window)
        residual = (predict(coef_val,g)-target)[...,validation]
        relative = residual.square().mean(-1)/target[...,validation].square().mean(-1).clamp_min(1e-9)
        confidence = (1-relative).clamp(0,.95)[:,:,None,None]
        coeff = local_map(g,target,valid,window)
        coeff = F.interpolate(coeff.flatten(1,2),size=prior.shape[-2:],mode='bilinear',align_corners=False)
        coeff = coeff.reshape(1,msi.shape[1],lr.shape[1],*prior.shape[-2:])
        detail = predict(coeff,highpass(msi,size))
        # Extract the same frequency component from both alternatives before blending.
        changes.append(confidence*highpass(detail-highpass(prior,size),size=5))
        diagnostic.append(dict(filter=size, window=window, validation_relative_mse=error,
                               mean_confidence=float(confidence.mean())))
    update = sum(changes)/len(changes)
    if not torch.isfinite(update).all():
        raise FloatingPointError('Non-finite cross-scale detail update')
    return (prior+.85*update).clamp(0,1),(prior+1.00*update).clamp(0,1),diagnostic
