"""Build the diffusers models from their JSON architecture files."""

import json
from pathlib import Path

import torch
from diffusers.models.autoencoders.vae import VectorQuantizer
from diffusers.models.autoencoders.vq_model import VQModel
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

COMMITMENT_COST = 0.25


def build_vqvae(architecture: Path) -> VQModel:
    """A VQ-VAE ready for training."""
    model = _fix_quantizer(VQModel(**_read(architecture)))
    # Recomputing activations in the backward pass saves about 60% of GPU memory
    # at 512 px, for 30% more time. diffusers supports it in the encoder and
    # decoder but does not declare it on VQModel.
    model._supports_gradient_checkpointing = True
    model.enable_gradient_checkpointing()
    return model


def load_vqvae(directory: Path) -> VQModel:
    return _fix_quantizer(VQModel.from_pretrained(directory))


def build_unet(architecture: Path, latent_channels: int) -> UNet2DModel:
    """The input is the noisy latent concatenated with the reference latent."""
    return UNet2DModel(
        **_read(architecture),
        in_channels=2 * latent_channels,
        out_channels=latent_channels,
    )


def build_scheduler() -> DDIMScheduler:
    """A sigmoid beta schedule over 1000 steps."""
    start, end = 0.00085, 0.012
    betas = torch.sigmoid(torch.linspace(-6, 6, 1000)) * (end - start) + start
    return DDIMScheduler(trained_betas=betas.tolist(), clip_sample=False)


def _fix_quantizer(model: VQModel) -> VQModel:
    # diffusers defaults to `legacy=True`, which swaps the weights of the codebook
    # and commitment losses (CompVis/taming-transformers#46).
    config = model.config
    quantizer = VectorQuantizer(
        config["num_vq_embeddings"],
        config["vq_embed_dim"] or config["latent_channels"],
        beta=COMMITMENT_COST,
        legacy=False,
    )
    quantizer.load_state_dict(model.quantize.state_dict())
    model.quantize = quantizer
    return model


def _read(architecture: Path) -> dict:
    return json.loads(architecture.read_text(encoding="utf-8"))
