"""Fit the offline Physical Degradation Modules (PDM) using training observations."""
import argparse
from pathlib import Path
import time

import cv2
import h5py
import numpy as np
import torch
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F

from ..data import DATASETS, OBSERVATION, PATCHES, SEED, digest, load_gt, observe, seed_all
from .base_degradation import BaseDegradationEstimator
from ..inference import write_json


PAVIA_TRAIN = [937, 691, 257, 476, 753, 803, 415, 1159, 1094, 441, 207, 618]
PAVIA_VAL = [1138, 338]
CHIKUSEI_TRAIN = [(scene, y, x) for scene in (2, 3)
                  for y, x in [(32, 48), (120, 408), (286, 196), (386, 454)]]
CHIKUSEI_VAL = [(scene, 482, 56) for scene in (2, 3)]
STAGES = (450, 750, 1250)


def pavia_locations(data_root, tiles):
    image = loadmat(data_root / "data/pavia.mat")["pavia"].astype(np.float32).mean(2)
    locations = []
    for tile in tiles:
        gray = tile.mean(0)
        matches = []
        for a in (gray, gray.T):
            for dy, dx in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                corr = cv2.matchTemplate(image, np.ascontiguousarray(a[::dy, ::dx]), cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(corr)
                matches.append((score, x, y))
        score, x, y = max(matches)
        assert score > .98, (score, x, y)
        locations.append([y, x, *gray.shape, score])
    return locations


def disjoint(a, b):
    y, x, h, w, *_ = a
    yy, xx, hh, ww, *_ = b
    return y + h <= yy or yy + hh <= y or x + w <= xx or xx + ww <= x


def train_arrays(data_root, name):
    records = []
    train, val = [], []
    if name in ("Pavia", "Houston"):
        src = "Dataset/phase1/pavia/Pavia-train.h5"
        with h5py.File(data_root / src) as f:
            tiles = [f["GT"][i].astype(np.float32) for i in PAVIA_TRAIN + PAVIA_VAL]
        test = pavia_locations(data_root, [load_gt(data_root, "Pavia", i)[0] for i in PATCHES["Pavia"]])
        boxes = pavia_locations(data_root, tiles)
        for i, (tile, box) in enumerate(zip(tiles, boxes)):
            assert all(disjoint(box, b) for b in test)
            for b in (boxes[-2:] if i < len(PAVIA_TRAIN) else boxes[:-2]):
                assert disjoint(box, b)
            is_train = i < len(PAVIA_TRAIN)
            (train if is_train else val).append(tile)
            records.append(dict(file=src, index=(PAVIA_TRAIN + PAVIA_VAL)[i],
                                location=box, split="train" if is_train else "validation"))
    if name in ("Chikusei", "Houston"):
        with h5py.File(data_root / DATASETS["Chikusei"]) as f:
            test_groups = set(f["coords"][:][PATCHES["Chikusei"], 0])
        src = "Dataset/Chikusei.h5"
        with h5py.File(data_root / src) as f:
            for scene, y, x in CHIKUSEI_TRAIN + CHIKUSEI_VAL:
                assert scene not in test_groups
                tile = f["GT"][scene, :, y:y+128, x:x+128].astype(np.float32)
                is_train = (scene, y, x) in CHIKUSEI_TRAIN
                (train if is_train else val).append(tile)
                records.append(dict(file=src, scene=scene, location=[y, x, 128, 128],
                                    split="train" if is_train else "validation"))
    if name == "Houston":
        def resample(tile):
            idx = np.rint(np.linspace(0, tile.shape[0] - 1, 48)).astype(int)
            return tile[idx]
        train = [resample(a) for a in train]
        val = [resample(a) for a in val]
    return train, val, records


def fit_base_degradation(train):
    # Equal-sized center crops keep estimator weights equal across patches.
    crop_x, crop_y = [], []
    for x, y in train:
        dx, dy = [(v - 16) // 2 for v in x.shape[-2:]]
        crop_x.append(x[..., dx:dx+16, dy:dy+16])
        crop_y.append(y[..., 4*dx:4*dx+64, 4*dy:4*dy+64])
    return BaseDegradationEstimator(torch.cat(crop_x), torch.cat(crop_y), 11).fit(ite=15000)


def down(image, kernel, boundary="zeros"):
    channels = image.shape[1]
    weights = kernel[None, None].expand(channels, 1, -1, -1).contiguous()
    if boundary == "reflect":
        image = F.pad(image, (5,)*4, mode="reflect")
    return F.conv2d(image, weights, stride=4, padding=5 if boundary == "zeros" else 0,
                    groups=channels)


class SpaDown(nn.Module):
    def __init__(self):
        super().__init__()
        grid = torch.arange(-2, 3, dtype=torch.float32)
        radial = grid.square()[:, None] + grid.square()[None, :]
        self.optical_logits = nn.Parameter(-radial/4)
        self.phase_logits = nn.Parameter(torch.full((2,), -1.1))
        self.residual = nn.Parameter(torch.zeros(11, 11))

    def forward(self):
        optical = self.optical_logits.flatten().softmax(0).reshape(5, 5)
        optical = (optical + optical.flip((0, 1))) * .5
        beta = .18 * self.phase_logits.sigmoid()
        taps = torch.stack((-beta, .5+beta, .5+beta, -beta), dim=1)
        phase = taps[0, :, None] * taps[1, None, :]
        optical_with_phase = F.conv_transpose2d(phase[None, None], optical[None, None])[0, 0]
        core = F.pad(optical_with_phase, (3, 0, 3, 0))
        residual = .004 * self.residual.tanh()
        return core + residual - residual.mean(), residual - residual.mean()


def spectral_candidates(lr, mapped):
    lr = F.avg_pool2d(lr, 3, 1, 1, count_include_pad=False)[..., 2:-2, 2:-2]
    mapped = F.avg_pool2d(mapped, 3, 1, 1, count_include_pad=False)[..., 2:-2, 2:-2]
    x = lr.transpose(0, 1).flatten(1)
    y = mapped.transpose(0, 1).flatten(1)
    errors = (x[:, None, :] - y[None, :, :]).square().mean(2).T
    return errors.argsort(dim=1)


class SpeDown(nn.Module):
    def __init__(self, channels, peaks):
        super().__init__()
        bands = torch.arange(channels, device=peaks.device, dtype=torch.float32)
        self.register_buffer("bands", bands)
        self.center = nn.Parameter(peaks.float())
        self.width_logits = nn.Parameter(torch.full_like(self.center, -1.9))
        delta = bands[None, :] - peaks[:, None]
        self.free_logits = nn.Parameter(-2 * delta.abs())
        self.residual_gate = nn.Parameter(torch.full_like(self.center, -1.5))

    def forward(self):
        center = self.center.clamp(-.8, self.bands.numel()-.2)
        width = .18 + 1.2 * self.width_logits.sigmoid()
        base = (-.5 * ((self.bands[None, :] - center[:, None]) / width[:, None]).square()).softmax(1)
        residual = self.free_logits.softmax(1)
        fraction = .35 * self.residual_gate.sigmoid()[:, None]
        return (1-fraction) * base + fraction * residual, fraction


def fit_structured(name, target, lr, msi, inputs):
    target.mkdir(parents=True, exist_ok=True)
    metadata = target / "fit.json"
    if metadata.is_file() and (target / 'offline.pt').is_file():
        return
    spatial = SpaDown().cuda()
    with torch.no_grad():
        start_kernel, _ = spatial()
        candidates = spectral_candidates(lr, down(msi, start_kernel))
    spectral = SpeDown(lr.shape[1], candidates[:, 0]).cuda()
    channel_scale = lr.std(dim=(0, 2, 3), keepdim=True).mean().clamp_min(.03)
    trace = []
    start = time.perf_counter()
    for stage, steps, active in (
        ("spectral", STAGES[0], (spectral,)),
        ("spatial", STAGES[1], (spatial,)),
        ("joint", STAGES[2], (spatial, spectral)),
    ):
        for module in (spatial, spectral):
            module.requires_grad_(module in active)
        optimizer = torch.optim.Adam([p for mod in active for p in mod.parameters()], lr=.025)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.002)
        for _ in range(steps):
            kernel, residual = spatial()
            response, fraction = spectral()
            mapped = F.conv2d(lr, response[:, :, None, None])
            degraded = down(msi, kernel)
            difference = ((degraded - mapped) / channel_scale)[..., 2:-2, 2:-2]
            loss = difference.square().mean() + .2 * difference.abs().mean()
            loss = loss + 2 * residual.square().mean() + .0002 * fraction.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
        value = float(loss.detach())
        assert torch.isfinite(loss.detach())
        trace.append(dict(stage=stage, updates=steps, objective=value))
        print(name, stage, trace[-1], flush=True)
    with torch.no_grad():
        kernel, residual = spatial()
        response, fraction = spectral()
        mse = (down(msi, kernel)-F.conv2d(lr, response[:, :, None, None]))[..., 2:-2, 2:-2].square().mean()
    torch.cuda.synchronize()
    assert kernel.shape == (11, 11) and torch.allclose(kernel.sum(), kernel.new_tensor(1.))
    assert torch.all(response >= 0) and torch.allclose(response.sum(1), response.new_ones(4))
    kernel = kernel.cpu()
    response = response.cpu()
    tmp = target / "offline.tmp"
    torch.save(dict(kernel=kernel, response=response,
                    spatial_state={k: v.cpu() for k, v in spatial.state_dict().items()},
                    spectral_state={k: v.cpu() for k, v in spectral.state_dict().items()}), tmp)
    tmp.replace(target / "offline.pt")
    write_json(metadata, dict(
        dataset=name, inputs=inputs, train_crop_pairs=lr.shape[0], trace=trace,
        test_patches=PATCHES[name], training_inner_mse=float(mse),
        initial_band_candidates=candidates[:, :5].tolist(), response_peaks=response.argmax(1).tolist(),
        spectral_residual_fraction=fraction.flatten().tolist(), spatial_negative_mass=float(-kernel.clamp_max(0).sum()),
        fit_seconds=time.perf_counter()-start, kernel_sha256=digest(kernel.numpy()),
        srf_sha256=digest(response.numpy())))


def training_observations(tile, dataset, index):
    lr, msi, _, _, info = observe(np.clip(tile, 0, 1), OBSERVATION, SEED, dataset, index)
    return torch.tensor(lr[None], device="cuda"), torch.tensor(msi[None], device="cuda"), info


def fit_pdm_offline(data_root, pdm_dir, dataset):
    seed_all(SEED)
    home = pdm_dir / dataset
    home.mkdir(parents=True, exist_ok=True)
    if (home / "blend_both.pt").is_file():
        print(f"Kept existing {home / 'blend_both.pt'}")
        return
    if dataset == "Houston":
        tile, valid = load_gt(data_root, dataset, 0)
        lr, msi, info = training_observations(tile, dataset, 0)
        starts = [(y,x) for y in (0,64,128) for x in (0,80)]
        assert all(y+128 <= valid[0] and x+128 <= valid[1] for y,x in starts)
        lr_batch = torch.cat([lr[..., y//4:y//4+32, x//4:x//4+32] for y,x in starts])
        msi_batch = torch.cat([msi[..., y:y+128, x:x+128] for y,x in starts])
        inputs = dict(source_patches=[0], input_sha256=info["input_sha256"], crop_starts_yx=starts)
        base_kernel, base_response = BaseDegradationEstimator(lr_batch, msi_batch, 11).fit(ite=15000)
    else:
        train, _, split = train_arrays(data_root, dataset)
        pairs = [training_observations(tile, dataset, i) for i,tile in enumerate(train)]
        base_kernel, base_response = fit_base_degradation([(lr, msi) for lr,msi,_ in pairs])
        lr_crops, msi_crops = [], []
        for lr,msi,_ in pairs:
            y,x = [(size-16)//2 for size in lr.shape[-2:]]
            lr_crops.append(lr[..., y:y+16, x:x+16])
            msi_crops.append(msi[..., 4*y:4*y+64, 4*x:4*x+64])
        lr_batch, msi_batch = torch.cat(lr_crops), torch.cat(msi_crops)
        inputs = dict(split=split, input_sha256=[info["input_sha256"] for _,_,info in pairs])

    structured_dir = home / "structured"
    fit_structured(dataset, structured_dir, lr_batch, msi_batch, inputs)
    structured = torch.load(structured_dir / "offline.pt", map_location="cuda", weights_only=True)
    kernel = base_kernel.cuda().lerp(structured["kernel"], .25).cpu()
    response = base_response.cuda().lerp(structured["response"], .25).cpu()
    temporary = home / "blend_both.tmp"
    torch.save(dict(kernel=kernel,response=response), temporary)
    temporary.replace(home / "blend_both.pt")
    write_json(home / "fit_manifest.json",
               dict(dataset=dataset, blend_weights=[.25,.25], base_updates=15000,
                    structured_updates=list(STAGES), train_inputs=inputs,
                    kernel_sha256=digest(kernel.numpy()), srf_sha256=digest(response.numpy())))
    print(f"Saved {home / 'blend_both.pt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PATCHES)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--pdm-dir", "--operator-dir", type=Path, default=Path("operators"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("offline PDM fitting requires a CUDA-capable PyTorch installation")
    torch.set_num_threads(2)
    fit_pdm_offline(args.data_root, args.pdm_dir, args.dataset)


if __name__ == "__main__":
    main()
