"""Callbacks of the training stages.

With several GPUs every process runs each hook, so whatever writes a file does so
on the first process only (`trainer.is_global_zero`). Nothing here may wait for
the other processes: the others go on training while the first writes.
"""

from pathlib import Path
from typing import Any, Protocol, cast

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger

from hanzigen.dataset.pairs import GlyphBatch
from hanzigen.seeds import derived_seed
from hanzigen.training import console  # noqa: F401  (quietens Lightning)
from hanzigen.training.grid import save_grid


class FastMatmul(L.Callback):
    """Trade a little precision for speed in float32 matrix products. Done here,
    not before `fit`, because a process started by `fit` has its own settings."""

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str):
        torch.set_float32_matmul_precision("high")


class SeedEachEpoch(L.Callback):
    """Seed the noise of each epoch by itself: a checkpoint does not keep the
    state of the random generators."""

    def __init__(self, seed: int):
        self.seed = seed

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        epoch, rank = trainer.current_epoch, trainer.global_rank
        torch.manual_seed(derived_seed(self.seed, "noise", epoch, rank))


class Previews(Protocol):
    PREVIEW_LABELS: tuple[str, ...]

    def preview(self, batch: GlyphBatch) -> list[torch.Tensor]: ...


class StopOnDivergence(L.Callback):
    """A loss that is not a number never recovers, so stop right away."""

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if not torch.isfinite(outputs["loss"]):
            raise RuntimeError(
                "the training loss is no longer a number. Lower the learning rate "
                "or set precision to 32-true."
            )


class BestCheckpoint(ModelCheckpoint):
    """Keep `best.ckpt`, the checkpoint of the epoch with the lowest `metric`.
    The exported model is made from it."""

    def __init__(self, metric: str, directory: Path):
        super().__init__(
            dirpath=directory,
            filename="best",
            monitor=metric,
            save_on_train_epoch_end=True,
            enable_version_counter=False,
        )
        self.best_file = directory / "best.ckpt"

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        # LPIPS is there from the first score on, not from the first epoch.
        if self.monitor in trainer.callback_metrics:
            super().on_train_epoch_end(trainer, pl_module)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # If the file is gone, the next score writes one again.
        if self.best_file.is_file():
            super().load_state_dict(state_dict)


class PreviewImages(L.Callback):
    """Save a grid of the same validation glyphs, one row per glyph."""

    def __init__(self, batch: GlyphBatch, directory: Path, every: int):
        self.batch = batch
        self.directory = directory
        self.every = every

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        epoch = trainer.current_epoch + 1
        if not trainer.is_global_zero:
            return
        if epoch % self.every and epoch not in (1, trainer.max_epochs):
            return
        module = cast("Previews", pl_module)
        path = self.directory / f"epoch_{epoch:04d}.png"
        save_grid(module.preview(self.batch), module.PREVIEW_LABELS, path)
        if isinstance(trainer.logger, MLFlowLogger):
            trainer.logger.experiment.log_artifact(
                trainer.logger.run_id, str(path), "previews"
            )
