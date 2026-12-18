"""The space the diffusion model works in.

Latents are quantized VQ-VAE outputs, shifted and scaled to zero mean and unit
variance. Diffusion adds unit-variance noise, so a latent with a much smaller
spread would be drowned out (Rombach et al., 2022, appendix G).
"""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from diffusers.models.autoencoders.vq_model import VQModel


@dataclass(frozen=True)
class LatentStats:
    """Normalization is `(latent - shift) * scale`."""

    shift: float
    scale: float

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LatentStats:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


@torch.no_grad()
def encode(vqvae: VQModel, images: torch.Tensor) -> torch.Tensor:
    quantized, _, _ = vqvae.quantize(vqvae.encode(images).latents)
    return quantized


@torch.no_grad()
def decode(vqvae: VQModel, latents: torch.Tensor) -> torch.Tensor:
    # A generated latent is decoded as it is, without snapping to the codebook.
    return vqvae.decode(latents, force_not_quantize=True).sample


@torch.no_grad()
def measure_stats(vqvae: VQModel, batches: Iterable[torch.Tensor]) -> LatentStats:
    """One shift and scale for all channels, over every image in `batches`."""
    device = next(vqvae.parameters()).device
    count, total, squares = 0, 0.0, 0.0
    for images in batches:
        latents = encode(vqvae, images.to(device)).double()
        count += latents.numel()
        total += latents.sum().item()
        squares += latents.square().sum().item()
    mean = total / count
    std = max(squares / count - mean**2, 1e-12) ** 0.5
    return LatentStats(shift=mean, scale=1 / std)
