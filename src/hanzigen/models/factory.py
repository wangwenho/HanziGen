"""Build the diffusers models from their JSON architecture files."""

from pathlib import Path

import torch
from diffusers.models.autoencoders.vae import VectorQuantizer
from diffusers.models.autoencoders.vq_model import VQModel
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from hanzigen.models.architecture import BUILT_IN, read_architecture


def build_vqvae(architecture: str, commitment_cost: float) -> VQModel:
    """A new VQ-VAE. `architecture` is `default` or the path of a JSON file."""
    return _fix_quantizer(_build(VQModel, architecture, "vqvae"), commitment_cost)


def load_vqvae(directory: Path) -> VQModel:
    # Without `accelerate`, diffusers warns that it loads the slow way: say so.
    model = VQModel.from_pretrained(directory, low_cpu_mem_usage=False)
    # The commitment cost only weighs a training loss, and is not saved.
    return _fix_quantizer(model, model.quantize.beta)


def save_memory_in_training(model: VQModel) -> None:
    """Recompute activations in the backward pass: about 60% less GPU memory at
    512 px, for 30% more time. diffusers supports it in the encoder and decoder
    but does not declare it on VQModel. It adds functions to the model that cannot
    be pickled, so a training that starts processes calls this inside each."""
    model._supports_gradient_checkpointing = True
    model.enable_gradient_checkpointing()


def build_unet(architecture: str, latent_channels: int) -> UNet2DModel:
    """The input is the noisy latent concatenated with the reference latent."""
    return _build(
        UNet2DModel,
        architecture,
        "unet",
        in_channels=2 * latent_channels,
        out_channels=latent_channels,
    )


def build_scheduler(
    timesteps: int, beta_start: float, beta_end: float
) -> DDIMScheduler:
    """Noise per step along a sigmoid, like the `sigmoid` schedule of diffusers'
    DDPM scheduler, which DDIM lacks."""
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


def _build[Model](
    model: type[Model], architecture: str, kind: str, **fixed: int
) -> Model:
    """Construct a model from its architecture. A mistake in a file of yours is an
    error that names it, not a traceback."""
    settings = read_architecture(architecture, kind)
    where = "the built-in architecture" if architecture == BUILT_IN else architecture
    if clash := sorted(fixed.keys() & settings.keys()):
        raise ValueError(f"{where}: {', '.join(clash)} is set by the program")
    try:
        return model(**settings, **fixed)
    except TypeError as error:
        raise ValueError(f"{where}: {error}") from None
