# PEARL-Diff

**Physically Guided Endmember–Abundance Reconstruction with Local Constraints.** PEARL-Diff is an unsupervised method for hyperspectral image fusion. This repository contains the archived six-endmember baseline with offline PDM. It uses a frozen Student-64 diffusion prior, gradient guidance, a sample-adapted three-branch AESR, and cross-scale local detail transfer.

| Setting | Reference value |
| --- | --- |
| Diffusion latent channels | 3 |
| AESR endmembers | 6 |
| Observed MSI channels | 4 |
| Spatial scale | 4× |
| Denoising steps | 500 |
| AESR updates | 1 per step plus 750 final updates |
| PDM updates on test patches | 0 |
| Offline SpaDown and SpeDown blends | 0.25 each |
| Detail transfer weight | 0.85 |
| Random seed | 42 |

## Installation

The benchmark used Python 3.12.3, PyTorch 2.8.0, torchvision 0.23.0 and CUDA 12.8. Select the build appropriate for your CUDA driver. For CUDA 12.8:

    python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r requirements.txt

## Required files

Supply the Student-64 inference checkpoint (student_c_best.pth, containing config and model entries) and one frozen blend_both.pt per dataset. Each operator file must contain kernel of shape (11, 11) and response of shape (4, C). Place the files under operators/Pavia/, operators/Chikusei/ and operators/Houston/, or pass a different parent directory. Weights and datasets are separate from this source package.

| Dataset | Test file under the data root | Zero-based test patches |
| --- | --- | --- |
| Pavia | Dataset/phase1/pavia/Pavia-test.h5 | 0, 1, 2, 3 |
| Chikusei | Dataset/Chikusei_GT.h5 | 1, 7, 17, 40, 47 |
| Houston | data/Houston.mat | 1, 2, 3 |

Pavia and Chikusei use the HDF5 GT array in [N,C,H,W] order. The Houston MATLAB v7.3 file uses the ori_data array in [C,H,W] order on disk. The loader splits Houston into 256-row patches, reflect-pads inputs and crops the output to the valid region before evaluation.

The benchmark synthesizes LR-HSI using a 5×5 anisotropic Gaussian with standard deviations 2 and 1 and a 45° rotation, followed by bicubic 4× reduction. HR-MSI uses four narrow-band selections. Ground truth is used to synthesize the observations and score the reconstruction. AESR adaptation uses the observations.

## Benchmark evaluation

    python -m fusion.inference Pavia 2 --data-root /path/to/data-root --checkpoint /path/to/student_c_best.pth --pdm-dir /path/to/operators --save-cube

Omit the patch index to evaluate all registered test patches for the dataset. Per-patch metrics are written to results/. The --save-cube option saves the reconstruction in [C,H,W] order. The default uses 500 denoising steps. The --steps 130 option sets the schedule used in the step analysis, with 880 AESR updates.

[reference_metrics.json](reference_metrics.json) contains one archived 500-step result per dataset, with hashes for checking the inputs, frozen operators and schedule against a reproduction.

## Fit PDM offline

Existing blend_both.pt files can be used directly. To generate operator files from training observations:

    python -m fusion.pdm.fit Houston --data-root /path/to/data-root --pdm-dir /path/to/operators

This fits the base spatial and spectral degradations and structured SpaDown/SpeDown corrections on the training split and applies the archived 25% blend for each operator. Houston uses patch 0. Pavia additionally needs Dataset/phase1/pavia/Pavia-train.h5 and data/pavia.mat. Chikusei additionally needs Dataset/Chikusei.h5 and the coordinates in Dataset/Chikusei_GT.h5. Split IDs and crops are in fusion/pdm/fit.py. The command retains existing final operator files and records hashes for newly fitted files.

This release starts from the Student-64 checkpoint and includes offline operator fitting and benchmark inference.

## Third-party source

See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream source and license notices.

## Component names and manuscript correspondence

| Manuscript component | Source entry |
| --- | --- |
| Frozen pretrained diffusion | fusion/guided_diffusion/create.py, fusion/guided_diffusion/diffusion.py |
| Abundance-Endmember Spectral Reconstruction (AESR) | fusion/aesr/reconstruction.py |
| Low-Frequency Path, High-Frequency Path and Spatial Gate | AESR abundance branch in fusion/aesr/reconstruction.py |
| Prototype-Guided Spectral Attention and Spectral Refinement | AESR endmember branch in fusion/aesr/reconstruction.py |
| Physical Degradation Modules (PDM), SpaDown and SpeDown | fusion/pdm/__init__.py, fusion/pdm/fit.py |
| Fusion Constraint Functions (FCF) | fusion/fcf.py |
| Cross-scale local detail transfer | fusion/cross_scale_detail_transfer.py |

The release preserves the archived 500-step variant. It uses a residual, three-branch AESR with observation-noise modeling and per-patch adaptation. The tested PDM uses a blended spatial kernel and spectral response. These differ from the manuscript formulation describing 130 steps, a frozen AESR with A·E reconstruction and convolutional SpaDown/SpeDown residuals. The archived baseline uses an anisotropic Gaussian and FCF edge weight 0.5. The manuscript draft describes an isotropic Gaussian and FCF edge weight 1.0. The PDM checkpoint still uses the blend_both.pt filename and the original kernel/response keys so existing files can be used directly.
