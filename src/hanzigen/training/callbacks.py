"""Callbacks of the training stages.

With several GPUs every process runs each hook, so whatever writes a file does
so on the first one only, and nothing may wait for the others.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger

from hanzigen.dataset.pairs import GlyphBatch
from hanzigen.seeds import derived_seed
from hanzigen.terminal import Bar, say
from hanzigen.training import quiet  # noqa: F401  (quietens Lightning)
from hanzigen.training.grid import save_grid


class FastMatmul(L.Callback):
    """Trade a little precision for faster float32 matrix products.

    Done here, not before `fit`: a process started by `fit` has its own settings.
    """

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str):
        torch.set_float32_matmul_precision("high")


class SeedEachEpoch(L.Callback):
    """Seed the noise of each epoch by itself.

    A checkpoint does not keep the state of the random generators.
    """

    def __init__(self, seed: int):
        self.seed = seed

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        epoch, rank = trainer.current_epoch, trainer.global_rank
        torch.manual_seed(derived_seed(self.seed, "noise", epoch, rank))


class EpochReport(L.Callback):
    """A line per epoch, and in a terminal a bar for the current one.

    With `score_every`, the line of a scored epoch has its LPIPS.
    """

    def __init__(self, step: str, score_every: int | None = None):
        self.step = step
        self.score_every = score_every
        self.bar: Bar | None = None  # made in the process that trains

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        self.started = time.monotonic()
        self.loss = torch.zeros((), device=pl_module.device)
        self.batches = 0
        if trainer.is_global_zero:
            total = int(trainer.num_training_batches)
            self.bar = Bar(self.step, total, self._epoch(trainer), heartbeat=False)

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.loss += outputs["loss"].detach()
        self.batches += 1
        if self.bar:
            self.bar.advance()

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if self.bar:
            self.bar.describe(f"{self._epoch(trainer)} validating")

    def scoring(self, trainer: L.Trainer, batches: int) -> Callable[[], None]:
        """Show the score being computed.

        Call the result after each of its `batches`.
        """
        if not self.bar:  # not the first process
            return lambda: None
        self.bar.restart(batches, f"{self._epoch(trainer)} scoring")
        return self.bar.advance

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        self._close()
        if not trainer.is_global_zero:
            return
        metrics = trainer.callback_metrics
        values = [f"loss {self.loss.item() / self.batches:.4f}"]
        if "val/loss" in metrics:
            values.append(f"val {metrics['val/loss'].item():.4f}")
        # The metrics keep the last score, so only say it when it is new.
        if self.score_every and self._scored(trainer) and "val/lpips" in metrics:
            values.append(f"lpips {metrics['val/lpips'].item():.4f}")
        minutes, seconds = divmod(round(time.monotonic() - self.started), 60)
        values.append(f"{minutes}m{seconds:02d}s")
        say(self.step, f"{self._epoch(trainer)}  {'  '.join(values)}")

    def on_exception(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        exception: BaseException,
    ) -> None:
        self._close()

    def _close(self) -> None:
        if self.bar:
            self.bar.close()
            self.bar = None

    def _epoch(self, trainer: L.Trainer) -> str:
        return f"{trainer.current_epoch + 1}/{trainer.max_epochs}"

    def _scored(self, trainer: L.Trainer) -> bool:
        epoch = trainer.current_epoch + 1
        assert self.score_every
        return epoch % self.score_every == 0 or epoch == trainer.max_epochs


class Previews(Protocol):
    PREVIEW_LABELS: tuple[str, ...]

    def preview(self, batch: GlyphBatch) -> list[torch.Tensor]: ...


class StopOnDivergence(L.Callback):
    """A loss that is not a number never recovers, so stop right away."""

    def __init__(self, folder: Path):
        self.folder = folder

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
                "the training loss is no longer a number. Set precision to 32-true "
                "and run the same command. To lower the learning rate instead, "
                f"delete {self.folder} first."
            )


class BestCheckpoint(ModelCheckpoint):
    """Keep `best.ckpt`, the epoch with the lowest `metric`.

    The exported model is made from it.
    """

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
