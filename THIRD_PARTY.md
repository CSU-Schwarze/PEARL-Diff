# Third-party source

- The archived sampler in fusion/guided_diffusion/diffusion.py credits [MCG diffusion](https://github.com/hyungjin-chung/MCG_diffusion). Fusion changes the observation guidance and coefficient estimation. The upstream Apache 2.0 license is in [licenses/MCG_diffusion.txt](licenses/MCG_diffusion.txt). The sampler also retains the DDPM reference for the noise-schedule routine.
- The model factory in fusion/guided_diffusion/create.py retains its reference to [DDPM-CD](https://github.com/wgcban/ddpm-cd/blob/b0213c0049bab215e470326d97499ae69416a843/model/networks.py#L82). The upstream repository's MIT license is in [licenses/ddpm-cd.txt](licenses/ddpm-cd.txt).

A repository-wide license has not been assigned to the Fusion-specific code.
