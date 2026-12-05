"""Per-scene abundance/endmember adaptation using only the two observations."""
import torch
from torch import nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.SiLU())


class SampleAESR(nn.Module):
    def __init__(self, channels, components, feature_channels):
        super().__init__()
        self.abundance_stem = block(feature_channels, 24)
        self.abundance_context = block(24, 32)
        self.abundance_head = nn.Conv2d(56, components, 1)
        self.spectral_encoder = nn.Sequential(nn.Linear(2*channels, 64), nn.SiLU(),
                                              nn.Linear(64, channels))
        self.endmember_codes = nn.Parameter(torch.zeros(components, channels))
        nn.init.zeros_(self.abundance_head.weight)
        nn.init.zeros_(self.abundance_head.bias)
        nn.init.zeros_(self.spectral_encoder[-1].weight)
        nn.init.zeros_(self.spectral_encoder[-1].bias)

    def abundances(self, features):
        shallow = self.abundance_stem(features)
        deep = self.abundance_context(F.avg_pool2d(shallow, 2))
        deep = F.interpolate(deep, size=shallow.shape[-2:], mode='bilinear', align_corners=False)
        return self.abundance_head(torch.cat((shallow, deep), dim=1)).softmax(dim=1)

    def endmembers(self, lr, prototypes):
        mean = lr.mean(dim=(0, 2, 3)).expand_as(prototypes)
        correction = self.spectral_encoder(torch.cat((prototypes, mean), dim=1))
        return (prototypes.clamp(1e-4, 1-1e-4).logit() + correction + self.endmember_codes).sigmoid()


def fit_aesr(lr, msi, latent, prior, kernel, response, updates=750, components=32):
    """Return an abundance/endmember correction of the frozen rank-3 reconstruction."""
    lr, msi, latent, prior = (t.detach() for t in (lr, msi, latent, prior))
    kernel = kernel.detach()
    response = response.detach()
    pixels = lr[0].flatten(1).T
    center = pixels.mean(0)
    basis = torch.linalg.svd(pixels-center, full_matrices=False).Vh[:12]
    spread = ((pixels-center)@basis.T).std(0).clamp_min(.008)
    prototypes = []
    distance = torch.full_like(pixels[:, 0], float('inf'))
    index = ((pixels-center)**2).sum(1).argmax()
    for _ in range(components):
        prototype = pixels[index]
        prototypes.append(prototype)
        distance = torch.minimum(distance, ((pixels-prototype)**2).mean(1))
        index = distance.argmax()
    prototypes = torch.stack(prototypes)

    def down(image):
        channels = image.shape[1]
        weight = kernel.reshape(1, 1, *kernel.shape).expand(channels, 1, -1, -1).contiguous()
        padded = F.pad(image, (kernel.shape[-1]//2,)*4, mode='reflect')
        return F.conv2d(padded, weight, stride=4, groups=channels)

    def features(hsi, ms, a, initial):
        high = F.conv2d(initial-center[None, :, None, None], basis[:, :, None, None])
        low = F.conv2d(hsi-center[None, :, None, None], basis[:, :, None, None])
        low = F.interpolate(low, size=ms.shape[-2:], mode='bicubic', align_corners=False)
        return torch.cat((high/spread[None, :, None, None], low/spread[None, :, None, None],
                          ms*3, a*2-1), dim=1)

    full = features(lr, msi, latent, prior)
    base_lr = down(prior)
    base_msi = F.conv2d(prior, response[:, :, None, None])
    reduced = features(down(lr), down(msi), down(latent), base_lr)
    net = SampleAESR(lr.shape[1], components, full.shape[1]).to(lr.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=.00015)
    traces = []

    def decode(a, e):
        return F.conv2d(a, e.T[:, :, None, None].contiguous())

    for step in range(updates):
        optimizer.zero_grad(set_to_none=True)
        e = net.endmembers(lr, prototypes)
        a = net.abundances(full) - 1/components
        pred_lr = base_lr + decode(down(a), e)
        msi_delta = F.conv2d(a, (response@e.T)[:, :, None, None])
        msi_error = base_msi + msi_delta - msi
        pred_reduced = base_lr + decode(net.abundances(reduced) - 1/components, e)
        correction = decode(a, e)
        pred = prior + correction
        hsi_loss = F.mse_loss(pred_lr[..., 2:-2, 2:-2], lr[..., 2:-2, 2:-2])
        msi_hp = msi_error - F.avg_pool2d(msi_error, 5, stride=1, padding=2, count_include_pad=False)
        msi_loss = msi_hp.square().mean()
        reduced_loss = F.mse_loss(pred_reduced[..., 2:-2, 2:-2], lr[..., 2:-2, 2:-2])
        prior_loss = correction.square().mean()
        loss = hsi_loss + .5*msi_loss + .25*reduced_loss + 1.5*prior_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .25)
        optimizer.step()
        schedule.step()
        if (step+1) % 200 == 0 or step+1 == updates:
            vals = [float(v.detach()) for v in (loss,hsi_loss,msi_loss,reduced_loss,prior_loss)]
            assert all(torch.isfinite(torch.tensor(vals)))
            traces.append(dict(step=step+1, loss=vals))
            print('AESR', step+1, vals, flush=True)
    with torch.no_grad():
        a = net.abundances(full)
        e = net.endmembers(lr, prototypes)
        assert torch.allclose(a.sum(dim=1), torch.ones_like(a[:, 0]), atol=1e-5)
        pred = (prior + decode(a - 1/components, e)).clamp(0, 1)
        assert torch.isfinite(pred).all()
    return pred, traces, sum(p.numel() for p in net.parameters())
