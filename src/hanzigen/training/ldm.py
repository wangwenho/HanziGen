"""Stage 2: learn to draw the target glyph, guided by the reference glyph."""

import copy
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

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
# LPIPS on all 64 evaluation glyphs at once needs about 4 GB at 512 px, more than a
# training step; a few glyphs at a time give the same mean with a small peak.
LPIPS_CHUNK = 16


def perceptual_distance(images: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """LPIPS between grayscale images in [-1, 1]; lower is better."""
    total = images.new_zeros(())
    for start in range(0, len(images), LPIPS_CHUNK):
        part = slice(start, start + LPIPS_CHUNK)
        distance = learned_perceptual_image_patch_similarity(
            images[part].clamp(-1, 1).repeat(1, 3, 1, 1),
            truth[part].repeat(1, 3, 1, 1),
            net_type="alex",
        )
        total = total + distance * len(images[part])
    return total / len(images)


def ema_name(decay: float) -> str:
    """Metric and folder suffix of an average, for example `ema0.999`."""
    return f"ema{decay:g}"


class LDMModule(L.LightningModule):
    latent_shift: torch.Tensor
    latent_scale: torch.Tensor

    def __init__(
        self,
        vqvae: VQModel,
        unet: UNet2DModel,
        scheduler: DDIMScheduler,
        stats: latent.LatentStats,
        eval_batches: Iterable[GlyphBatch],
        lr: float,
        epochs: int,
        ema_decays: Sequence[float] = (),
    ) -> None:
        super().__init__()
        self.vqvae = vqvae.requires_grad_(False).eval()
        self.unet = unet
        # Exponential moving averages of the U-Net weights, one per decay. They do
        # not change the training; they are drawn and scored next to the raw
        # weights. As submodules they are saved in the checkpoint, so a resumed run
        # keeps its averages.
        self.ema_decays = tuple(ema_decays)
        self.ema_unets = torch.nn.ModuleList(
            copy.deepcopy(unet).requires_grad_(False).eval() for _ in self.ema_decays
        )
        self.scheduler = scheduler
        self.eval_batches = eval_batches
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

    @torch.no_grad()
    def on_train_batch_end(
        self, outputs: Any, batch: GlyphBatch, batch_idx: int
    ) -> None:
        if not self.ema_decays:
            return
        weights = [p.detach() for p in self.unet.parameters()]
        for decay, ema in zip(self.ema_decays, self.ema_unets, strict=True):
            # A short warm-up, so the first steps do not keep the random start.
            step = self.global_step
            rate = 1 - min(decay, (1 + step) / (10 + step))
            torch._foreach_lerp_(list(ema.parameters()), weights, rate)

    def on_validation_epoch_end(self) -> None:
        epoch = self.current_epoch + 1
        if epoch % EVAL_EVERY and epoch != self.epochs:
            return
        scored = {"val/lpips": self.unet}
        for decay, ema in zip(self.ema_decays, self.ema_unets, strict=True):
            scored[f"val/lpips_{ema_name(decay)}"] = cast("UNet2DModel", ema)
        totals = dict.fromkeys(scored, 0.0)
        count = 0
        for batch in self.eval_batches:
            count += len(batch["codepoint"])
            for name, unet in scored.items():
                _, truth, generated = self.preview(batch, unet)
                distance = perceptual_distance(generated, truth)
                totals[name] += distance.item() * len(truth)
        for name, total in totals.items():
            self.log(name, total / count)

    @torch.no_grad()
    def preview(
        self, batch: GlyphBatch, unet: UNet2DModel | None = None
    ) -> list[torch.Tensor]:
        """Columns: reference, target, generated (by `unet`, default the raw one)."""
        unet = unet or self.unet
        reference = batch["reference"].to(self.device)
        batch_size = 8
        generated = [
            self.decode(
                sample(
                    unet,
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

    def export(self, directory: Path, unet: UNet2DModel | None = None) -> None:
        """Save a U-Net to `directory` and the scheduler next to it."""
        (unet or self.unet).save_pretrained(directory)
        self.scheduler.save_pretrained(directory.parent / "scheduler")
