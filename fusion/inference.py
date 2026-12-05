"""Archived Fusion sampling with portable paths and fixed six-endmember evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import metrics
from .aesr.reconstruction import AESR
from .data import DATASETS, OBSERVATION, PATCHES, SEED, digest, load_gt, observe, seed_all
from .cross_scale_detail_transfer import cross_scale_local_detail_transfer
from .pdm import FrozenPDM


ENDMEMBERS = 6
METRICS = ("PSNR", "SAM", "SSIM", "ERGAS", "RMSE")


def build_model(checkpoint_path):
    from .guided_diffusion import create
    opt=json.loads(Path(__file__).with_name('base.json').read_text())
    opt['diffusion']['diffusion_steps']=500
    opt['diffusion']['acce_steps']=500
    # Match the RNG state after teacher construction, without retaining it at inference.
    original=create.define_G(opt['model'])
    cpu_state=torch.get_rng_state()
    cuda_state=torch.cuda.get_rng_state()
    del original
    checkpoint=torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    opt['model']=checkpoint['config']
    model,diff=create.create_model_and_diffusion_RS(opt)
    from .guided_diffusion.sr3_modules.unet import PositionalEncoding
    model.noise_level_mlp[0]=PositionalEncoding(128)
    model.noise_level_mlp[1]=torch.nn.Linear(128,256)
    model.load_state_dict(checkpoint['model'],strict=True)
    model.requires_grad_(False)
    model.cuda().eval()
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(cuda_state)
    create.gd.tqdm = lambda iterator: iterator
    return model, diff


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def reset_rng(state):
    m.seed_all(SEED)
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])


def respaced(diff, steps):
    original_times = np.rint(np.linspace(0, 499, steps)).astype(int)
    assert diff.num_timesteps == 500 and len(set(original_times)) == steps
    if steps == 500:
        return diff, original_times
    cumulative = np.asarray(diff.alphas_cumprod)[original_times]
    betas = 1. - cumulative / np.r_[1., cumulative[:-1]]
    reduced = type(diff)(betas=betas, accsteps=steps)
    assert np.allclose(reduced.alphas_cumprod, cumulative, rtol=1e-10, atol=1e-12)
    return reduced, original_times


class DiffusionStepAESR:
    def __init__(self, adapter, reference_times):
        self.adapter = adapter
        self.reference_times = reference_times

    def guided(self, rgb, prior, timestep):
        return self.adapter.guided(rgb, prior, int(self.reference_times[timestep]))


def sample(model, diff, x, y, kernel, response, aesr, times, ablation):
    c, h, w = x.shape[1], *y.shape[-2:]
    diffusion_channels = 3
    interval = (c + 1) // (diffusion_channels + 1)
    param = dict(scale=4, eta1=2., eta2=2., k_s=11, lambda_edge=.5, lambda_cos=.5,
                 lambda_sum1=0, lambda_A_tv=0, lambda_A_wtv=1.2, lambda_entropy=0,
                 spa_down_kernel=kernel.repeat(c, 1, 1, 1), spe_down_response=response,
                 Band=torch.tensor([(i+1)*interval-1 for i in range(diffusion_channels)], dtype=torch.int, device=x.device))
    for name, key in (("no_edge", "lambda_edge"), ("no_cos", "lambda_cos"), ("no_wtv", "lambda_A_wtv")):
        if ablation in (name, "no_optional_fcf_terms"):
            param[key] = 0
    if aesr is not None:
        param["aesr"] = DiffusionStepAESR(aesr, times)
    shape = (1, c, h, w)
    iterator = diff.sample_loop_progressive(model, shape, Rr=diffusion_channels, clip_denoised=True,
        model_condition={"LRHS": x, "PAN": y}, param=param, sample_method="ddpm", res="opt")
    for i, (state, e, residual) in enumerate(iterator):
        pass
    assert i + 1 == len(times)
    with torch.no_grad():
        rgb = (state["sample"] + 1) / 2
        prior = ((e @ rgb.flatten(2)).reshape(shape) + residual).clamp(0,1)
    return rgb.clamp(0,1), prior


def run(dataset, patch, data_root, checkpoint, pdm_dir, output_dir, steps=500, save_cube=False):
    operator_path = pdm_dir / dataset / "blend_both.pt"
    for path in (checkpoint, operator_path, data_root / DATASETS[dataset]):
        if not path.is_file():
            raise FileNotFoundError(f"Required input is missing: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("Fusion inference requires a CUDA-capable PyTorch installation.")
    seed_all(SEED)
    model, full_diff = build_model(checkpoint)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    diff, times = respaced(full_diff, steps)
    gt, valid = load_gt(data_root, dataset, patch)
    lr, msi, _, _, obs = observe(gt, OBSERVATION, SEED, dataset, patch)
    x = torch.tensor(lr[None], device="cuda")
    y = torch.tensor(msi[None], device="cuda")
    pdm = FrozenPDM.load(operator_path, x.shape[1])
    kernel, response = pdm.spa_down_kernel, pdm.spe_down_response
    reset_rng(rng)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    aesr = AESR(x, y, kernel, response, ENDMEMBERS, "noise")
    rgb, prior = sample(model, diff, x, y, kernel, response, aesr, times, "full")
    refined, _, _, _ = aesr.adapt_final(rgb, prior)
    assert aesr.calls == steps and aesr.updates == steps + 750
    reconstruction, _, _ = cross_scale_local_detail_transfer(x, y, refined, kernel, valid)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin

    h, w = valid
    image = reconstruction.detach()[..., :h, :w].cpu()
    reference = torch.from_numpy(gt[None, :, :h, :w].copy())
    scores = {key: float(getattr(metrics, "calculate_"+key.lower())(
        image if key == "SSIM" else image[0], reference if key == "SSIM" else reference[0]))
        for key in METRICS}
    if not all(np.isfinite(value) for value in scores.values()):
        raise FloatingPointError("Non-finite evaluation score.")
    home = output_dir / dataset / f"s{steps}_r6_full_clean"
    home.mkdir(parents=True, exist_ok=True)
    if save_cube:
        temp = home / f"patch{patch}_cube.tmp.npz"
        np.savez_compressed(temp, fusion=image[0].numpy())
        temp.replace(home / f"patch{patch}_cube.npz")
    record = dict(model="Fusion", dataset=dataset, patch=patch, seed=SEED, steps=steps,
                  rank=ENDMEMBERS, pdm_updates=0, aesr_updates=aesr.updates,
                  detail_weight=.85, metrics=scores, elapsed_seconds=elapsed, observation=obs,
                  input_sha256=obs["input_sha256"], kernel_sha256=digest(kernel.detach().cpu().numpy()),
                  srf_sha256=digest(response.detach().cpu().numpy()),
                  sampling_alphas_sha256=hashlib.sha256(np.asarray(diff.alphas_cumprod).tobytes()).hexdigest())
    write_json(home / f"patch{patch}.json", record)
    print(dataset, patch, scores)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PATCHES)
    parser.add_argument("patch", type=int, nargs="?", help="Omit to evaluate all registered test patches.")
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Student-64 diffusion checkpoint.")
    parser.add_argument("--pdm-dir", "--operator-dir", type=Path, default=Path("operators"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--save-cube", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.steps <= 500:
        parser.error("--steps must be between 2 and 500")
    patches = PATCHES[args.dataset]
    if args.patch is not None and args.patch not in patches:
        parser.error(f"test patch must be one of {patches}")
    torch.set_num_threads(2)
    for patch in patches if args.patch is None else (args.patch,):
        run(args.dataset, patch, args.data_root, args.checkpoint, args.pdm_dir,
            args.output_dir, args.steps, args.save_cube)


if __name__ == "__main__":
    main()
