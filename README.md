# PEARL-Diff

Official Code Repo for Paper "**Unsupervised Edge-aware Physically Guided Diffusion Model for Hyperspectral Image Fusion**". Physically Guided Endmember–Abundance Reconstruction with Local Constraints (PEARL-Diff) is an unsupervised method for hyperspectral and multispectral image fusion. 

## Installation

The benchmark used Python 3.12.3, PyTorch 2.8.0, torchvision 0.23.0 and CUDA 12.8. Select the build appropriate for your CUDA driver. For CUDA 12.8:

    python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r requirements.txt

## Component names and correspondence

| Paper component | Code entry |
| --- | --- |
| Frozen pretrained diffusion | fusion/guided_diffusion/create.py, fusion/guided_diffusion/diffusion.py |
| Abundance-Endmember Spectral Reconstruction (AESR) | fusion/aesr/reconstruction.py |
| Low-Frequency Path, High-Frequency Path and Spatial Gate | AESR abundance branch in fusion/aesr/reconstruction.py |
| Prototype-Guided Spectral Attention and Spectral Refinement | AESR endmember branch in fusion/aesr/reconstruction.py |
| Physical Degradation Modules (PDM), SpaDown and SpeDown | fusion/pdm/__init__.py, fusion/pdm/fit.py |
| Fusion Constraint Functions (FCF) | fusion/fcf.py |
