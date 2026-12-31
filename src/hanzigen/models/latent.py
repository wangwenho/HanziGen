"""The space the diffusion model works in.

Latents are quantized VQ-VAE outputs, shifted and scaled so that those of the
target glyphs have zero mean and unit variance. Diffusion adds unit-variance
noise, which would drown out a much smaller spread (Rombach et al., 2022,
appendix G). The reference latents, the condition, use the same numbers.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from diffusers.models.autoencoders.vq_model import VQModel

from hanzigen.files import read_json, write_json


@dataclass(frozen=True)
class LatentStats:
    """Normalization is `(latent - shift) * scale`."""

    shift: float
    scale: float

    def save(self, path: Path) -> None:
        write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> LatentStats:
        return cls(**read_json(path))


def normalize(
    latents: torch.Tensor, shift: float | torch.Tensor, scale: float | torch.Tensor
) -> torch.Tensor:
    """From the space of the VQ-VAE to that of the diffusion."""
    return (latents - shift) * scale


def denormalize(
    latents: torch.Tensor, shift: float | torch.Tensor, scale: float | torch.Tensor
) -> torch.Tensor:
    return latents / scale + shift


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
        # Summed in float64 on the CPU, which Apple GPUs cannot do.
        latents = encode(vqvae, images.to(device)).cpu().double()
        count += latents.numel()
        total += latents.sum().item()
        squares += latents.square().sum().item()
    mean = total / count
    std = max(squares / count - mean**2, 1e-12) ** 0.5
    return LatentStats(shift=mean, scale=1 / std)
