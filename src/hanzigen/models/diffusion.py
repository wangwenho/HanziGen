"""Sampling a latent with DDIM."""

import torch
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler


def initial_noise(
    codepoints: list[int], shape: tuple[int, ...], seed: int
) -> torch.Tensor:
    """Noise that depends only on the seed and the character, so a glyph does not
    change with the batch it is generated in."""
    noise = []
    for codepoint in codepoints:
        generator = torch.Generator().manual_seed((seed << 21) + codepoint)
        noise.append(torch.randn(shape, generator=generator))
    return torch.stack(noise)


@torch.no_grad()
def sample(
    unet: UNet2DModel,
    scheduler: DDIMScheduler,
    reference: torch.Tensor,
    codepoints: list[int],
    steps: int,
    seed: int = 0,
) -> torch.Tensor:
    """The latents of the glyphs of `codepoints`: noise made into a glyph in
    `steps` DDIM steps, guided by the latents of the `reference` glyphs."""
    latents = initial_noise(codepoints, reference.shape[1:], seed).to(reference)
    scheduler.set_timesteps(steps)
    for timestep in scheduler.timesteps:
        model_input = torch.cat([latents, reference], dim=1)
        noise = unet(model_input, timestep.to(reference.device)).sample
        step = scheduler.step(noise, int(timestep), latents, return_dict=False)
        latents = step[0]
    return latents
