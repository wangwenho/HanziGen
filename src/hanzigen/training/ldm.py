"""Stage 2: learn to draw the target glyph, guided by the reference glyph."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import cast

import lightning as L
import torch
from diffusers.models.autoencoders.vq_model import VQModel
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.nn.functional import mse_loss
from torchmetrics.functional.image import learned_perceptual_image_patch_similarity

from hanzigen.data.dataset import GlyphBatch
from hanzigen.models import latent
from hanzigen.models.diffusion import sample
from hanzigen.training.optim import adam_with_cosine_decay

# Drawing glyphs takes many U-Net passes, so quality is only measured now and then.
EVAL_EVERY = 10
SAMPLE_STEPS = 50


def perceptual_distance(images: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """LPIPS between grayscale images in [-1, 1]; lower is better."""
    return learned_perceptual_image_patch_similarity(
        images.clamp(-1, 1).repeat(1, 3, 1, 1),
        truth.repeat(1, 3, 1, 1),
        net_type="alex",
    )


class LDMModule(L.LightningModule):
    latent_shift: torch.Tensor
    latent_scale: torch.Tensor

    def __init__(
        self,
        vqvae: VQModel,
        unet: UNet2DModel,
        scheduler: DDIMScheduler,
        stats: latent.LatentStats,
        eval_glyphs: GlyphBatch,
        lr: float,
        epochs: int,
    ) -> None:
        super().__init__()
        self.vqvae = vqvae.requires_grad_(False).eval()
        self.unet = unet
        self.scheduler = scheduler
        self.eval_glyphs = eval_glyphs
        self.lr = lr
        self.epochs = epochs
        # Buffers, so a resumed run keeps the values it was started with.
        self.register_buffer("latent_shift", torch.tensor(stats.shift))
        self.register_buffer("latent_scale", torch.tensor(stats.scale))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return (
            latent.encode(self.vqvae, images) - self.latent_shift
        ) * self.latent_scale

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latent.decode(
            self.vqvae, latents / self.latent_scale + self.latent_shift
        )

    def training_step(self, batch: GlyphBatch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: GlyphBatch, batch_idx: int) -> None:
        self._step(batch, "val")

    def _step(self, batch: GlyphBatch, stage: str) -> torch.Tensor:
        target = self.encode(batch["target"])
        reference = self.encode(batch["reference"])
        noise = torch.randn_like(target)
        timesteps = torch.randint(
            0,
            self.scheduler.config["num_train_timesteps"],
            (len(target),),
            device=self.device,
        )
        noisy = self.scheduler.add_noise(
            target, noise, cast("torch.IntTensor", timesteps)
        )
        predicted = self.unet(torch.cat([noisy, reference], dim=1), timesteps).sample
        loss = mse_loss(predicted, noise)
        self.log(f"{stage}/loss", loss, batch_size=len(target), prog_bar=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        epoch = self.current_epoch + 1
        if epoch % EVAL_EVERY and epoch != self.epochs:
            return
        _, truth, generated = self.preview(self.eval_glyphs)
        self.log("val/lpips", perceptual_distance(generated, truth))

    @torch.no_grad()
    def preview(self, batch: GlyphBatch) -> list[torch.Tensor]:
        """Columns: reference, target, generated."""
        reference = batch["reference"].to(self.device)
        batch_size = 8
        generated = [
            self.decode(
                sample(
                    self.unet,
                    self.scheduler,
                    self.encode(reference[i : i + batch_size]),
                    batch["codepoint"][i : i + batch_size].tolist(),
                    steps=SAMPLE_STEPS,
                )
            )
            for i in range(0, len(reference), batch_size)
        ]
        return [reference, batch["target"].to(self.device), torch.cat(generated)]

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return adam_with_cosine_decay(self.unet.parameters(), self.lr, self.epochs)

    def export(self, directory: Path) -> None:
        self.unet.save_pretrained(directory / "unet")
        self.scheduler.save_pretrained(directory / "scheduler")
        stats = latent.LatentStats(self.latent_shift.item(), self.latent_scale.item())
        (directory / "latent.json").write_text(
            json.dumps(asdict(stats), indent=2) + "\n", encoding="utf-8"
        )
