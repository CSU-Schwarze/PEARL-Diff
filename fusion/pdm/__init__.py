"""Physical Degradation Modules (PDM) used by the archived Fusion pipeline."""
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class FrozenPDM:
    """Trained SpaDown kernel and SpeDown spectral response."""

    spa_down_kernel: torch.Tensor
    spe_down_response: torch.Tensor

    @classmethod
    def load(cls, checkpoint: Path, spectral_bands: int) -> "FrozenPDM":
        state = torch.load(checkpoint, map_location="cuda", weights_only=True)
        kernel, response = state["kernel"], state["response"]
        if kernel.shape != (11, 11) or response.shape != (4, spectral_bands):
            raise ValueError("PDM checkpoint has incompatible SpaDown or SpeDown dimensions.")
        return cls(kernel, response)


def spe_down(image, response):
    """Apply the frozen spectral response in the original sampler layout."""
    return torch.matmul(image.permute(0, 2, 3, 1), response.T).permute(0, 3, 1, 2)
