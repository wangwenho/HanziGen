"""The trained model as a function, for `generate` and `evaluate`."""

from collections.abc import Callable

import torch
from diffusers.models.unets.unet_2d import UNet2DModel

from hanzigen import hardware
from hanzigen.config import Config
from hanzigen.models import latent
from hanzigen.models.diffusion import sample
from hanzigen.models.factory import build_scheduler, load_vqvae
from hanzigen.paths import RunPaths


def load_drawer(
    config: Config, steps: int, seed: int
) -> Callable[[torch.Tensor, list[int]], torch.Tensor]:
    """Load a function from reference images to glyphs in [-1, 1].

    It takes the code points of the images too. `check_model` has to have passed:
    the noising process is taken from `config`.
    """
    paths = RunPaths(config.name)
    vqvae_stage, unet_stage = paths.stage("vqvae"), paths.stage("ldm")
    device = hardware.device(config.hardware)
    vqvae = load_vqvae(vqvae_stage.model).to(device).eval()
    unet = (
        UNet2DModel.from_pretrained(unet_stage.model, low_cpu_mem_usage=False)
        .to(device)
        .eval()
    )
    ldm = config.ldm
    scheduler = build_scheduler(ldm.train_timesteps, ldm.beta_start, ldm.beta_end)
    stats = latent.LatentStats.load(vqvae_stage.latent)

    def draw(references: torch.Tensor, codepoints: list[int]) -> torch.Tensor:
        condition = latent.encode(vqvae, references.to(device))
        condition = latent.normalize(condition, stats.shift, stats.scale)
        drawn = sample(unet, scheduler, condition, codepoints, steps=steps, seed=seed)
        drawn = latent.denormalize(drawn, stats.shift, stats.scale)
        return latent.decode(vqvae, drawn).clamp(-1, 1)

    return draw
