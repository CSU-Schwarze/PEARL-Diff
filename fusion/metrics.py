"""Metrics preserved from the benchmark evaluation."""
import numpy as np
import torch


def calculate_psnr(pred, gt):
    mse = torch.mean((pred - gt) ** 2)
    if mse == 0: return 100.0
    return 10 * torch.log10(1.0 / mse).item()


def calculate_sam(pred, gt):
    nom = torch.sum(pred * gt, dim=0)
    denom = torch.norm(pred, dim=0) * torch.norm(gt, dim=0)
    cos_theta = torch.clamp(nom / (denom + 1e-8), -1.0, 1.0)
    sam = torch.acos(cos_theta)
    return torch.mean(sam).item() * (180 / np.pi)


def calculate_rmse(pred, gt):
    mse = torch.mean((pred - gt) ** 2)
    return torch.sqrt(mse).item()


def calculate_ergas(pred, gt, scale=4):
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    n_bands = gt_np.shape[0]
    rmse_per_band = []
    for i in range(n_bands):
        rmse_b = np.sqrt(np.mean((pred_np[i] - gt_np[i])**2))
        mean_gt_b = np.mean(gt_np[i]) + 1e-8
        rmse_per_band.append((rmse_b / mean_gt_b)**2)
    ergas = 100 * (1.0 / scale) * np.sqrt(np.mean(rmse_per_band))
    return ergas


def calculate_ssim(pred, gt):
    try:
        from skimage.metrics import structural_similarity as ssim
    except ImportError:
        return 0.0
    pred_np = np.clip(pred.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)
    gt_np = np.clip(gt.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)
    return ssim(gt_np, pred_np, data_range=1.0, channel_axis=-1)
