"""Build the diffusers models from their JSON architecture files."""

from pathlib import Path

import torch
from diffusers.models.autoencoders.vae import VectorQuantizer
from diffusers.models.autoencoders.vq_model import VQModel
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from hanzigen.models.architecture import read_architecture


def build_vqvae(commitment_cost: float) -> VQModel:
    return _fix_quantizer(VQModel(**read_architecture("vqvae")), commitment_cost)


def load_vqvae(directory: Path) -> VQModel:
    # Without `accelerate`, diffusers warns that it loads the slow way: say so.
    model = VQModel.from_pretrained(directory, low_cpu_mem_usage=False)
    # The commitment cost only weighs a training loss, and is not saved.
    return _fix_quantizer(model, model.quantize.beta)


def save_memory_in_training(model: VQModel | UNet2DModel) -> None:
    """Recompute activations in the backward pass: less memory, more time.

    diffusers supports it in a VQModel but does not declare it there. It adds
    functions that cannot be pickled, so each training process calls this itself.
    """
    model._supports_gradient_checkpointing = True
    model.enable_gradient_checkpointing()


def build_unet(latent_channels: int) -> UNet2DModel:
    """A new U-Net, with channels that follow from the VQ-VAE.

    Its input is the noisy latent concatenated with the reference latent.
    """
    return UNet2DModel(
        **read_architecture("ldm"),
        in_channels=2 * latent_channels,
        out_channels=latent_channels,
    )


def build_scheduler(
    timesteps: int, beta_start: float, beta_end: float
) -> DDIMScheduler:
    """DDIM with noise per step along a sigmoid.

    Like the `sigmoid` schedule of diffusers' DDPM scheduler, which DDIM lacks.
    """
    betas = torch.sigmoid(torch.linspace(-6, 6, timesteps)) * (beta_end - beta_start)
    return DDIMScheduler(trained_betas=(betas + beta_start).tolist(), clip_sample=False)


def _fix_quantizer(model: VQModel, commitment_cost: float) -> VQModel:
    # diffusers defaults to `legacy=True`, which swaps the weights of the codebook
    # and commitment losses (CompVis/taming-transformers#46).
    config = model.config
    quantizer = VectorQuantizer(
        config["num_vq_embeddings"],
        config["vq_embed_dim"] or config["latent_channels"],
        beta=commitment_cost,
        legacy=False,
    )
    quantizer.load_state_dict(model.quantize.state_dict())
    model.quantize = quantizer
    return model
