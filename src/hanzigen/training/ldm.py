"""Stage 2: learn to draw the target glyph, guided by the reference glyph."""

import itertools
from collections.abc import Callable, Sized
from pathlib import Path
from typing import Any, cast

import lightning as L
import torch
from diffusers.models.autoencoders.vq_model import VQModel
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader

from hanzigen import metrics
from hanzigen.dataset.pairs import GlyphBatch
from hanzigen.models import latent
from hanzigen.models.diffusion import sample
from hanzigen.models.factory import save_memory_in_training
from hanzigen.seeds import SCORE_SEED
from hanzigen.training.callbacks import EpochReport
from hanzigen.training.optim import adam_with_cosine_decay


class LDMModule(L.LightningModule):
    PREVIEW_LABELS = ("reference", "target", "generated")
    latent_shift: torch.Tensor
    latent_scale: torch.Tensor

    def __init__(
        self,
        vqvae: VQModel,
        unet: UNet2DModel,
        scheduler: DDIMScheduler,
        stats: latent.LatentStats,
        eval_batches: DataLoader,
        lr: float,
        min_lr: float,
        epochs: int,
        score_every: int,
        sample_steps: int,
        compile_unet: bool,
        save_memory: bool,
    ) -> None:
        super().__init__()
        self.vqvae = vqvae.requires_grad_(False).eval()
        self.unet = unet
        self.scheduler = scheduler
        self.eval_batches = eval_batches
        self.lr = lr
        self.min_lr = min_lr
        self.epochs = epochs
        self.score_every = score_every
        self.sample_steps = sample_steps
        self.compile_unet = compile_unet
        self.save_memory = save_memory
        self.lpips = metrics.lpips()
        # Buffers, so a resumed run keeps the values it was started with.
        self.register_buffer("latent_shift", torch.tensor(stats.shift))
        self.register_buffer("latent_scale", torch.tensor(stats.scale))

    def setup(self, stage: str) -> None:
        # Here, not in `__init__`: neither can be pickled to the processes of a
        # training on several GPUs, so each sets up its own.
        if self.save_memory:
            save_memory_in_training(self.unet)
        if self.compile_unet:
            self.unet.compile()  # in place, so the names of the weights stay

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        latents = latent.encode(self.vqvae, images)
        return latent.normalize(latents, self.latent_shift, self.latent_scale)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latent.denormalize(latents, self.latent_shift, self.latent_scale)
        return latent.decode(self.vqvae, latents)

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
        self.log(
            f"{stage}/loss", loss, batch_size=len(target), sync_dist=stage == "val"
        )
        return loss

    def on_validation_epoch_end(self) -> None:
        epoch = self.current_epoch + 1
        if epoch % self.score_every and epoch != self.epochs:
            return
        # Each process draws every world_size-th batch of the same glyphs; the
        # metric adds up what all of them saw when it is computed.
        rank, processes = self.trainer.global_rank, self.trainer.world_size
        advance = self._scoring_progress(
            len(range(rank, len(cast("Sized", self.eval_batches)), processes))
        )
        for batch in itertools.islice(self.eval_batches, rank, None, processes):
            _, truth, generated = self.preview(batch)
            self.lpips.update(metrics.rgb(generated.clamp(-1, 1)), metrics.rgb(truth))
            advance()
        score = self.lpips.compute()
        self.lpips.reset()
        self.log("val/lpips", score, sync_dist=True)

    def _scoring_progress(self, batches: int) -> Callable[[], None]:
        callbacks = cast("Any", self.trainer).callbacks
        for callback in callbacks:
            if isinstance(callback, EpochReport):
                return callback.scoring(self.trainer, batches)
        return lambda: None

    @torch.no_grad()
    def preview(self, batch: GlyphBatch) -> list[torch.Tensor]:
        """Columns: reference, target, generated."""
        reference = batch["reference"].to(self.device)
        drawn = sample(
            self.unet,
            self.scheduler,
            self.encode(reference),
            batch["codepoint"].tolist(),
            steps=self.sample_steps,
            seed=SCORE_SEED,
        )
        return [reference, batch["target"].to(self.device), self.decode(drawn)]

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return adam_with_cosine_decay(
            self.unet.parameters(), self.lr, self.min_lr, self.epochs
        )

    def export(self, directory: Path) -> None:
        self.unet.save_pretrained(directory)
