"""Callbacks of the training stages.

With several GPUs every process runs each hook, so whatever writes a file does so
on the first process only (`trainer.is_global_zero`). Nothing here may wait for
the other processes: the others go on training while the first writes.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast

import lightning as L
import torch
from lightning.pytorch.loggers import MLFlowLogger
from torchvision.utils import make_grid, save_image

from hanzigen.dataset.pairs import GlyphBatch
from hanzigen.seeds import derived_seed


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


class ExportBest(L.Callback):
    """Save the model whenever `metric` reaches a new low. The metric has the same
    value in every process, so each keeps the best one, and the first saves."""

    def __init__(self, metric: str, export: Callable[[Path], None], directory: Path):
        self.metric = metric
        self.export = export
        self.directory = directory
        self.best = float("inf")

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        value = trainer.callback_metrics.get(self.metric)
        if value is not None and value.item() < self.best:
            self.best = value.item()
            if trainer.is_global_zero:
                self.export(self.directory)

    def state_dict(self) -> dict[str, Any]:
        return {"best": self.best}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # If the saved model is gone, the next score saves one again.
        if self.directory.is_dir():
            self.best = state_dict["best"]


class PreviewImages(L.Callback):
    """Save a grid of the same validation glyphs, one row per character."""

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
        columns = cast("Previews", pl_module).preview(self.batch)
        rows = torch.stack(columns, dim=1).flatten(0, 1)
        grid = make_grid((rows.float().clamp(-1, 1) + 1) / 2, nrow=len(columns))
        path = self.directory / f"epoch_{epoch:04d}.png"
        self.directory.mkdir(parents=True, exist_ok=True)
        save_image(grid, path)
        if isinstance(trainer.logger, MLFlowLogger):
            trainer.logger.experiment.log_artifact(
                trainer.logger.run_id, str(path), "previews"
            )
