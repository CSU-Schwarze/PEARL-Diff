"""Fusion Constraint Functions (FCF) for edge-aware reverse diffusion."""
import torch as th
import torch.nn.functional as nF


def cosine_loss(pred, gt):
    """计算余弦相似度损失"""
    nom = th.sum(pred * gt, dim=1) 
    denom = th.norm(pred, dim=1) * th.norm(gt, dim=1) 
    # 收缩边界，防止除 0 或极值导致的梯度爆炸
    cos_sim = th.clamp(nom / (denom + 1e-8), -1.0 + 1e-6, 1.0 - 1e-6)
    return th.mean(1.0 - cos_sim)

def spatial_gradients(img):
    dx = img[:, :, :, 1:] - img[:, :, :, :-1]
    dy = img[:, :, 1:, :] - img[:, :, :-1, :]
    return dx, dy

def abundance_regularizers(baseA, pan=None, eps=1e-8):
    """
    Physical constraints for latent abundance-like coefficients A.
    Returns:
        loss_sum1: encourage per-pixel sum-to-one
        loss_tv:   standard TV on A
        loss_wtv:  PAN-edge-aware weighted TV on A
        loss_entropy: low entropy => sparse / few active materials per pixel
    """
    loss_sum1 = th.mean(th.abs(baseA.sum(dim=1) - 1.0))

    A_dx, A_dy = spatial_gradients(baseA)
    loss_tv = th.mean(th.abs(A_dx)) + th.mean(th.abs(A_dy))

    if pan is not None:
        pan_dx, pan_dy = spatial_gradients(pan)
        edge_mag_x = th.mean(th.abs(pan_dx), dim=1, keepdim=True)
        edge_mag_y = th.mean(th.abs(pan_dy), dim=1, keepdim=True)
        wx = 1.0 / (edge_mag_x + 1e-3)
        wy = 1.0 / (edge_mag_y + 1e-3)
        loss_wtv = th.mean(wx * th.abs(A_dx)) + th.mean(wy * th.abs(A_dy))
    else:
        loss_wtv = th.tensor(0.0, device=baseA.device, dtype=baseA.dtype)

    loss_entropy = -th.mean(baseA * th.log(baseA + eps))
    return loss_sum1, loss_tv, loss_wtv, loss_entropy


def fusion_constraint_loss(estimated_lr_hsi, estimated_hr_msi, lr_hsi, hr_msi,
                           lr_hsi_edges, hr_msi_edges, regularizers, weights):
    """Compute the original physical, cosine, edge and weighted-TV terms."""
    loss_sum1, loss_tv, loss_wtv, loss_entropy = regularizers
    physical_hsi = th.norm(lr_hsi - estimated_lr_hsi)
    physical_msi = th.norm(hr_msi - estimated_hr_msi)

    cosine_msi = cosine_loss(estimated_hr_msi, hr_msi)
    cosine_hsi = cosine_loss(estimated_lr_hsi, lr_hsi)

    est_msi_dx, est_msi_dy = spatial_gradients(estimated_hr_msi)
    est_hsi_dx, est_hsi_dy = spatial_gradients(estimated_lr_hsi)
    msi_dx, msi_dy = hr_msi_edges
    hsi_dx, hsi_dy = lr_hsi_edges
    edge_msi = nF.l1_loss(est_msi_dx, msi_dx) + nF.l1_loss(est_msi_dy, msi_dy)
    edge_hsi = nF.l1_loss(est_hsi_dx, hsi_dx) + nF.l1_loss(est_hsi_dy, hsi_dy)

    return (
        physical_hsi + (weights['eta2'] / weights['eta1']) * physical_msi
        + weights.get('lambda_cos', 0.5) * (cosine_msi + cosine_hsi)
        + weights.get('lambda_edge', 0.5) * (edge_msi + edge_hsi)
        + weights.get('lambda_sum1', 0.05) * loss_sum1
        + weights.get('lambda_A_tv', 0.01) * loss_tv
        + weights.get('lambda_A_wtv', 0.02) * loss_wtv
        + weights.get('lambda_entropy', 0.002) * loss_entropy
    )
