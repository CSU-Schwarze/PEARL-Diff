
"""
This code started out as a PyTorch port of the following:
https://github.com/HJ-harry/MCG_diffusion/blob/main/guided_diffusion/gaussian_diffusion.py

The conditions are changed and coefficient matrix estimation is added.
"""

import enum
import math

import numpy as np
import torch as th
from torch.autograd import grad
import torch.nn.functional as nF
from functools import partial
import torch.nn.parameter as Para
import torch.optim as optim

from os.path import join as join
from torchvision.transforms import Compose
from tqdm.auto import tqdm

import scipy.io as sio
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ..fcf import abundance_regularizers, fusion_constraint_loss, spatial_gradients
from ..pdm import spe_down


# ==========================================
# Process snapshot saving utilities
# ==========================================
def _ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _tensor_to_chw_numpy(x):
    """Convert torch Tensor / ndarray to CHW numpy."""
    if isinstance(x, th.Tensor):
        x = x.detach().cpu().float().numpy()
    else:
        x = np.asarray(x)
    if x.ndim == 4:
        x = x[0]
    if x.ndim == 2:
        x = x[None, :, :]
    if x.ndim == 3 and x.shape[0] > 16 and x.shape[-1] <= 16:
        x = np.transpose(x, (2, 0, 1))
    return x.astype(np.float32)


def _select_rgb_bands(c, rgb_bands=None):
    if rgb_bands is not None and len(rgb_bands) >= 3:
        bands = [int(b) for b in rgb_bands[:3]]
        return [min(max(b, 0), c - 1) for b in bands]
    if c >= 64:
        return [min(60, c - 1), min(30, c - 1), min(10, c - 1)]
    if c >= 3:
        return [0, c // 2, c - 1]
    if c == 2:
        return [0, 1, 1]
    return [0, 0, 0]


def _normalize01(img):
    img = img.astype(np.float32)
    lo, hi = np.nanpercentile(img, 1), np.nanpercentile(img, 99)
    if hi <= lo:
        lo, hi = float(np.nanmin(img)), float(np.nanmax(img))
    return np.clip((img - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def _save_pseudo_rgb(x, save_path, rgb_bands=None, title=None):
    save_path = Path(save_path)
    _ensure_dir(save_path.parent)
    arr = _tensor_to_chw_numpy(x)
    bands = _select_rgb_bands(arr.shape[0], rgb_bands)
    rgb = np.transpose(arr[bands, :, :], (1, 2, 0))
    rgb = _normalize01(rgb)
    plt.figure(figsize=(5.2, 5.2))
    plt.imshow(rgb)
    if title:
        plt.title(title, fontsize=10)
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()


def _save_tensor_files(x, stem, mat_key='data'):
    stem = Path(stem)
    _ensure_dir(stem.parent)
    arr = _tensor_to_chw_numpy(x)
    np.save(str(stem) + '.npy', arr.astype(np.float32))
    try:
        sio.savemat(str(stem) + '.mat', {mat_key: arr.astype(np.float32)})
    except Exception:
        pass


def _save_A_visual_and_files(A, stem, rgb_bands=None):
    stem = Path(stem)
    _ensure_dir(stem.parent)
    _save_tensor_files(A, stem, mat_key='A')
    _save_pseudo_rgb(A, str(stem) + '_pseudoRGB.png', rgb_bands=rgb_bands, title=None)


def _save_E_visual_and_files(E, stem):
    stem = Path(stem)
    _ensure_dir(stem.parent)
    if isinstance(E, th.Tensor):
        E_np = E.detach().cpu().float().numpy()
    else:
        E_np = np.asarray(E, dtype=np.float32)
    E2 = E_np[0] if E_np.ndim == 3 else E_np
    np.save(str(stem) + '.npy', E2.astype(np.float32))
    try:
        sio.savemat(str(stem) + '.mat', {'E': E2.astype(np.float32)})
    except Exception:
        pass

    # E is [S, r]. Visualize it like a compact spectral basis block.
    plt.figure(figsize=(1.75, 2.25))
    ax = plt.gca()
    ax.imshow(E2, aspect='auto', cmap='turbo')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color('black')
    ax.set_xlabel(r'$\mathbf{E}\in\mathbb{R}^{S\times r}$', fontsize=10, labelpad=3)
    plt.tight_layout(pad=0.1)
    plt.savefig(str(stem) + '_heatmap.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()


def _latent_to_hrhsi(latent, E, add_res, shape):
    """Lift latent abundance-like tensor [B,r,H,W] to HR-HSI [B,C,H,W]."""
    Bb, Cc, Hh, Ww = shape
    A = th.clamp((latent + 1) / 2, 0.0, 1.0)
    hr = th.matmul(E, A.reshape(Bb, A.shape[1], -1)).reshape(Bb, Cc, Hh, Ww)
    hr = hr + add_res if isinstance(add_res, th.Tensor) else hr + float(add_res)
    return th.clamp(hr, 0.0, 1.0), A


def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(
        linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas

def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == 'quad':
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5,
                            n_timestep, dtype=np.float64) ** 2
    elif schedule == 'linear':
        betas = np.linspace(linear_start, linear_end,
                            n_timestep, dtype=np.float64)
    elif schedule == 'warmup10':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.1)
    elif schedule == 'warmup50':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.5)
    elif schedule == 'const':
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    elif schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1. / np.linspace(n_timestep,
                                 1, n_timestep, dtype=np.float64)
    elif schedule == "cosine":
        timesteps = (
            th.arange(n_timestep + 1, dtype=th.float64) /
            n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = th.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)
    elif schedule == "exp":
        k = 10
        alphas_cumprod = np.exp(-k * np.arange(n_timestep+1)/n_timestep)
        alphas_cumprod = np.flip(1-alphas_cumprod)
        alphas_cumprod = (alphas_cumprod - alphas_cumprod.min())/(alphas_cumprod.max() - alphas_cumprod.min())*(1-1e-3)+1e-3
        alphas = alphas_cumprod[1:]/alphas_cumprod[:-1]
        betas = 1-alphas
    else:
        raise NotImplementedError(schedule)
    return betas

def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.

    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making its job easier.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()  # use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # use the variational lower-bound
    RESCALED_KL = enum.auto()  # like KL, but rescale to estimate the full VLB

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL

class Param(th.nn.Module):
    def __init__(self, data):
        super(Param, self).__init__()
        self.E = Para.Parameter(data=data)
    
    def forward(self,):
        return self.E

class Sgdopt(th.nn.Module): 
    def __init__(self, init):
        super(Sgdopt, self).__init__()
        self.X = th.nn.parameter.Parameter(init)

    def forward(self,):
        return self.X
    
class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.

    Ported directly from here, and then adapted over time to further experimentation.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42

    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    """

    def __init__(
        self,
        *,
        betas,
        accsteps
    ):

        # Use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas

        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)

        # accelerate
        assert self.num_timesteps%accsteps == 0
        self.alphas_cumprod = self.alphas_cumprod[::int(self.num_timesteps/accsteps)]
        assert len(self.alphas_cumprod) == accsteps
        self.num_timesteps = accsteps
        alphas = np.append(self.alphas_cumprod[0], self.alphas_cumprod[1:]/self.alphas_cumprod[:-1])
        betas = 1.0 - alphas
        
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1]) 
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        self.sqrt_alphas_cumprod_prev = np.sqrt(np.append(1., self.alphas_cumprod)) # 比timesteps多了一位
        self.sqrt_one_minus_alphas_cumprod_prev = np.sqrt(1.0 - self.alphas_cumprod_prev) 
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (    # DDPM原文第(7)式这个tilde(beta)
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # easy beta
        # self.posterior_variance = (
        #     betas
        # )
        
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )

    def q_mean_variance(self, x_start, t):
        mean = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        )
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(
            self.log_one_minus_alphas_cumprod, t, x_start.shape
        )
        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(
        self, model, x, t, clip_denoised=True, denoised_fn=None
    ):
        B = x.shape[0]
        noise_level = th.FloatTensor([self.sqrt_alphas_cumprod_prev[int(t.item())+1]]).repeat(B, 1).to(x.device)   
   
        Ch,ms = x.shape[1],x.shape[-1] 

        model_output = []
        # 🛑 核心修改：强制关闭 UNet 内部的计算图构建，瞬间省下 90% 的显存！
        with th.no_grad():
            for b in range(Ch//3):
                model_output.append(model(x[:,b*3:b*3+3,:,:], noise_level))
            if Ch%3 != 0:
                model_output.append(model(x[:,-3:,:,:], noise_level)[:, -(Ch%3):, :,:])
        model_output = th.cat(model_output, dim=1)

        # model_output = model(x, noise_level) 

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x
        
        pred_xstart = process_xstart(   
                self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
                )
        model_mean, _, posterior_log_variance = self.q_posterior_mean_variance(
                x_start=pred_xstart, x_t=x, t=t
            )

        return {
            "mean": model_mean,
            "log_variance": posterior_log_variance,
            "pred_xstart": pred_xstart,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_xstart_from_xprev(self, x_t, t, xprev):
        assert x_t.shape == xprev.shape
        return (  # (xprev - coef2*x_t) / coef1
            _extract_into_tensor(1.0 / self.posterior_mean_coef1, t, x_t.shape) * xprev
            - _extract_into_tensor(
                self.posterior_mean_coef2 / self.posterior_mean_coef1, t, x_t.shape
            )
            * x_t
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def sample_loop(
        self,
        model,
        shape,
        Rr, 
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        model_condition=None,
        param=None,
        save_root=None,
        sample_method= None,
        res = None,
    ):
        finalX = None
        finalE = None
        

        for (sample, E, add_res) in self.sample_loop_progressive(
            model,
            shape,
            Rr,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_condition=model_condition,
            param=param,
            save_root=save_root,
            sample_method=sample_method,
            res = res
        ):
            finalX = sample
            finalE = E
            add_res = add_res
             
        return finalX["sample"], finalE, add_res

    def sample_loop_progressive(self,
        model,
        shape,
        Rr, 
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        model_condition=None,
        param=None,
        save_root=None,
        sample_method = None,
        res = None
        ):
        Bb, Cc, Hh, Ww = shape
        Rr = Rr
        
        device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        
        Eband = param['Band']

        if noise is not None:
            img = noise.clone()
            del noise
        else:
            img = th.randn((Bb, Rr, Hh, Ww), device=device) # size [B, r, H, W]

        indices = list(range(self.num_timesteps))[::-1] 
        indices = tqdm(indices)
        
        LRHS = model_condition["LRHS"]
        PAN = model_condition["PAN"]

        # ----------------------------------------------------------
        # Optional process snapshot saving.
        # Controlled by param["process_save"] from inference script.
        # ----------------------------------------------------------
        process_save = bool(param.get("process_save", False))
        process_dir = Path(param.get("process_save_dir", Path(save_root) / "process_snapshots" if save_root is not None else "process_snapshots"))
        process_img_dir = process_dir / "images"
        process_data_dir = process_dir / "matrices"
        process_step_dir = process_dir / "step_snapshots"
        target_step = int(param.get("save_target_step", 50))
        matrix_interval = int(param.get("save_matrix_interval", 10))
        rgb_bands = param.get("save_rgb_bands", None)
        hrmsi_rgb_channels = param.get("save_hrmsi_rgb_channels", None)

        if process_save:
            _ensure_dir(process_img_dir)
            _ensure_dir(process_data_dir)
            _ensure_dir(process_step_dir)
            _save_pseudo_rgb(PAN[0], process_img_dir / "input_HRMSI_pseudoRGB.png", rgb_bands=hrmsi_rgb_channels, title="Input HR-MSI")
            _save_pseudo_rgb(LRHS[0], process_img_dir / "input_LRHSI_pseudoRGB.png", rgb_bands=rgb_bands, title="Input LR-HSI")
            _save_tensor_files(PAN[0], process_data_dir / "input_HRMSI", mat_key="HRMSI")
            _save_tensor_files(LRHS[0], process_data_dir / "input_LRHSI", mat_key="LRHSI")

        radius = (param['k_s'] - 1) // 2
        def spa_down_blur(image):
            padded = nF.pad(image, (radius,) * 4, mode='reflect')
            return nF.conv2d(padded, weight=param['spa_down_kernel'], groups=Cc)
        lr_h, lr_w = LRHS.shape[-2], LRHS.shape[-1]
        if param.get('down_mode', 'stride') == 'bicubic':
            spa_down_subsample = lambda x: nF.interpolate(
                x,
                size=(lr_h, lr_w),
                mode='bicubic',
                align_corners=False,
            )
        else:
            spa_down_subsample = lambda x: x[:, :, ::param['scale'], ::param['scale']]

        ## estimate coefficient matrix E (on cpu)
        bimg = th.index_select(LRHS, 1, Eband).reshape(Bb, Rr, -1).cpu() # base tensor from LRHS

        # ==========================================================
        # Global fixed E support
        # If param["E_fixed"] is provided, use the same spectral basis
        # for all patches to avoid patch-wise spectral basis drift.
        # Otherwise, fall back to the original patch-wise least-square E.
        # ==========================================================
        if param.get("E_fixed", None) is not None:
            E = param["E_fixed"].to(device)
            if E.dim() == 2:
                E = E.unsqueeze(0)  # [C,R] -> [1,C,R]
            if E.shape[0] == 1 and Bb > 1:
                E = E.repeat(Bb, 1, 1)
            print("Use fixed global E:", tuple(E.shape))
            t1, t2 = None, None
        else:
            # estimate coefficient matrix E by solving least square problem
            t1 = th.matmul(bimg, bimg.transpose(1,2)) + 1e-4*th.eye(Rr).type(bimg.dtype)
            t2 = th.matmul(LRHS.reshape(Bb, Cc, -1).cpu(), bimg.transpose(1,2))
            E = th.matmul(t2, th.inverse(t1)).to(device)

        LRHS_l = th.matmul(E, bimg.to(device)).reshape(*LRHS.shape) # Y_l: low rank component of LRHS
        res_l = LRHS - LRHS_l # D(B(R)): downsampled blured residual part
        del bimg
        if t1 is not None:
            del t1, t2

        # Set residual part R
        if res == "opt":  # optimize ||D(B(R)) - res_l||_F^2 to get R
            print('Estimate residual by optimization!')
            SGDopt = Sgdopt(nF.interpolate(res_l, [Hh, Ww], mode='bicubic')).cuda()
            optimizer = optim.SGD(SGDopt.parameters(), lr=3)
            for i in range(100):
                add_res = SGDopt()
                loss = th.sum(th.pow(spa_down_subsample(spa_down_blur(add_res)) - res_l.to(device), 2))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            add_res = SGDopt().detach()
        elif res == "itp": # interpolate res_l to get R
            print('Estimate residual by interpolatation!')
            add_res = nF.interpolate(res_l, [Hh, Ww], mode='bicubic').to(device)
        else: # R=0
            print('No residual !')
            add_res = 0

        if process_save:
            _save_E_visual_and_files(E, process_data_dir / "E_initial")
            if isinstance(add_res, th.Tensor):
                _save_tensor_files(add_res[0], process_data_dir / "residual_R", mat_key="R")
                _save_pseudo_rgb(add_res[0], process_img_dir / "residual_R_pseudoRGB.png", rgb_bands=rgb_bands, title="Residual R")

        hr_msi_edges = spatial_gradients(PAN)
        lr_hsi_edges = spatial_gradients(LRHS)
        for i in indices:
            t = th.tensor(i * shape[0], device=device)

            # re-instantiate requires_grad for backpropagation
            img = img.requires_grad_()

            # Algorithm 1 line 2: sample A_{t-1} from p(A_{t-1}|A_t)
            if sample_method == 'ddpm':
                out = self.ddpm_sample(
                    model,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn
                )
        
            baseA = th.clamp((out["pred_xstart"] + 1) / 2, min=0.0, max=1.0)

            # abundance-like physical constraints on latent A
            regularizers = abundance_regularizers(baseA, pan=PAN)

            xhat_1 = th.matmul(E, baseA.reshape(Bb, Rr, -1)).reshape(*shape) + add_res  # \hat{X}_0 = Ax_3 E + R

            if 'aesr' in param:
                xhat_1 = param['aesr'].guided(baseA, xhat_1, int(i))
            estimated_lr_hsi = spa_down_subsample(spa_down_blur(xhat_1))
            estimated_hr_msi = spe_down(xhat_1, param["spe_down_response"])
            fcf_loss = fusion_constraint_loss(
                estimated_lr_hsi, estimated_hr_msi, LRHS, PAN,
                lr_hsi_edges, hr_msi_edges, regularizers, param,
            )
            fcf_gradient = grad(outputs=fcf_loss, inputs=img)[0]

            # Algorithm 1 line 5: 执行梯度引导，将生成图像拉向物理与光谱的正确分布
            img_before_guidance = img.detach()
            out["sample"] = out["sample"] - param['eta1'] * fcf_gradient
            out["sample"] = out["sample"].clamp(-1, 1)

            # ----------------------------------------------------------
            # Save requested process snapshots.
            # Here i is the current denoising step index, e.g. 50.
            # ----------------------------------------------------------
            if process_save:
                save_matrix_now = (matrix_interval > 0 and (int(i) % matrix_interval == 0)) or int(i) == 0
                save_target_now = (int(i) == target_step)

                with th.no_grad():
                    if save_matrix_now:
                        step_stem = f"step_{int(i):03d}"
                        _save_E_visual_and_files(E, process_data_dir / f"{step_stem}_E")
                        _save_A_visual_and_files(baseA[0], process_data_dir / f"{step_stem}_A_pred_xstart", rgb_bands=None)

                    if save_target_now:
                        step_prefix = f"step_{int(i):03d}"

                        # 1) X_t before gradient guidance.
                        _save_tensor_files(img_before_guidance[0], process_step_dir / f"{step_prefix}_Xt_before_guidance", mat_key="Xt")
                        _save_pseudo_rgb(img_before_guidance[0], process_img_dir / f"{step_prefix}_Xt_before_guidance_pseudoRGB.png", rgb_bands=None, title=f"X_t before guidance, step {int(i)}")

                        # 2) HR-HSI obtained by spectral lifting of X_t.
                        hr_from_xt, A_from_xt = _latent_to_hrhsi(img_before_guidance, E, add_res, shape)
                        _save_tensor_files(hr_from_xt[0], process_step_dir / f"{step_prefix}_HRHSI_from_Xt_spectral_lift", mat_key="HRHSI_from_Xt")
                        _save_pseudo_rgb(hr_from_xt[0], process_img_dir / f"{step_prefix}_HRHSI_from_Xt_spectral_lift_pseudoRGB.png", rgb_bands=rgb_bands, title=f"HR-HSI from X_t, step {int(i)}")
                        _save_A_visual_and_files(A_from_xt[0], process_step_dir / f"{step_prefix}_A_from_Xt", rgb_bands=None)

                        # 3) Denoised x0 estimate before gradient guidance, i.e., E @ baseA + R.
                        _save_tensor_files(xhat_1[0], process_step_dir / f"{step_prefix}_HRHSI_pred_xstart_before_guidance", mat_key="HRHSI_pred_before_guidance")
                        _save_pseudo_rgb(xhat_1[0], process_img_dir / f"{step_prefix}_HRHSI_pred_xstart_before_guidance_pseudoRGB.png", rgb_bands=rgb_bands, title=f"Predicted HR-HSI before guidance, step {int(i)}")
                        _save_A_visual_and_files(baseA[0], process_step_dir / f"{step_prefix}_A_pred_xstart_before_guidance", rgb_bands=None)

                        # 4) HR-HSI after gradient-guided update.
                        hr_after_guidance, A_after_guidance = _latent_to_hrhsi(out["sample"].detach(), E, add_res, shape)
                        _save_tensor_files(hr_after_guidance[0], process_step_dir / f"{step_prefix}_HRHSI_after_gradient_guidance", mat_key="HRHSI_after_guidance")
                        _save_pseudo_rgb(hr_after_guidance[0], process_img_dir / f"{step_prefix}_HRHSI_after_gradient_guidance_pseudoRGB.png", rgb_bands=rgb_bands, title=f"HR-HSI after guidance, step {int(i)}")
                        _save_A_visual_and_files(A_after_guidance[0], process_step_dir / f"{step_prefix}_A_after_gradient_guidance", rgb_bands=None)

                        print(f"   💾 [process] Saved target-step snapshots at denoising step {int(i):03d}")

            del fcf_gradient, baseA
            
            yield out, E, add_res
            img = out["sample"]
            # Clears out small amount of gpu memory. If not used, memory usage will accumulate and OOM will occur.
            img.detach_()

    def ddpm_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
    ):
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
        )
        noise = th.randn_like(x)
        nonzero_param = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0

        sample = out["mean"] + nonzero_param * th.exp(0.5 * out["log_variance"]) * noise 
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}
            

def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
