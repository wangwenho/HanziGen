"""Stage 1: learn to compress and restore glyph images."""

from pathlib import Path

import lightning as L
import torch
from diffusers.models.autoencoders.vq_model import VQModel
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.nn.functional import mse_loss

from hanzigen.dataset.pairs import GlyphBatch
from hanzigen.models.factory import save_memory_in_training
from hanzigen.training.optim import adam_with_cosine_decay


class VQVAEModule(L.LightningModule):
    PREVIEW_LABELS = ("original", "restored")

    def __init__(
        self,
        model: VQModel,
        lr: float,
        min_lr: float,
        epochs: int,
        compile_model: bool,
        save_memory: bool,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = lr
        self.min_lr = min_lr
        self.epochs = epochs
        self.compile_model = compile_model
        self.save_memory = save_memory

    def setup(self, stage: str) -> None:
        if self.save_memory:
            save_memory_in_training(self.model)
        if self.compile_model:
            self.model.compile()  # in place, so the names of the weights stay

    def training_step(self, batch: GlyphBatch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: GlyphBatch, batch_idx: int) -> None:
        self._step(batch, "val")

    def _step(self, batch: GlyphBatch, stage: str) -> torch.Tensor:
        # Both fonts are encoded at inference time, so both are learned.
        images = torch.cat([batch["target"], batch["reference"]])
        output = self.model(images)
        reconstruction = mse_loss(output.sample, images)
        loss = reconstruction + output.commit_loss
        size, across = len(images), stage == "val"
        self.log(f"{stage}/loss", loss, batch_size=size, sync_dist=across)
        self.log_dict(
            {
                f"{stage}/reconstruction": reconstruction,
                f"{stage}/quantization": output.commit_loss,
            },
            batch_size=size,
            sync_dist=across,
        )
        return loss

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return adam_with_cosine_decay(
            self.model.parameters(), self.lr, self.min_lr, self.epochs
        )

    @torch.no_grad()
    def preview(self, batch: GlyphBatch) -> list[torch.Tensor]:
        """Columns: original, restored. The target glyphs, then the reference."""
        images = torch.cat([batch["target"], batch["reference"]]).to(self.device)
        return [images, self.model(images).sample]

    def export(self, directory: Path) -> None:
        self.model.save_pretrained(directory)
