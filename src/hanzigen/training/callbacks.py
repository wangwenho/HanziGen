from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.loggers import MLFlowLogger
from torchvision.utils import make_grid, save_image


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
    """Save the model whenever `metric` reaches a new low."""

    def __init__(self, metric: str, export: Callable[[Path], None], directory: Path):
        self.metric = metric
        self.export = export
        self.directory = directory
        self.best = float("inf")

    @property
    def state_key(self) -> str:
        # Several of these can run at once, each for another metric.
        return f"ExportBest[{self.metric}]"

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        value = trainer.callback_metrics.get(self.metric)
        if value is not None and value.item() < self.best:
            self.best = value.item()
            self.export(self.directory)

    def state_dict(self) -> dict[str, Any]:
        return {"best": self.best}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # If the saved model is gone, the next score saves one again.
        if self.directory.is_dir():
            self.best = state_dict["best"]


class SampleImages(L.Callback):
    """Save a grid of the same validation glyphs, one row per character."""

    def __init__(
        self,
        columns: Callable[[], list[torch.Tensor]],
        directory: Path,
        every: int = 5,
    ):
        self.columns = columns
        self.directory = directory
        self.every = every

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        epoch = trainer.current_epoch + 1
        if epoch % self.every and epoch not in (1, trainer.max_epochs):
            return
        columns = self.columns()
        rows = torch.stack(columns, dim=1).flatten(0, 1)
        grid = make_grid((rows.float().clamp(-1, 1) + 1) / 2, nrow=len(columns))
        path = self.directory / f"epoch_{epoch:04d}.png"
        self.directory.mkdir(parents=True, exist_ok=True)
        save_image(grid, path)
        if isinstance(trainer.logger, MLFlowLogger):
            trainer.logger.experiment.log_artifact(
                trainer.logger.run_id, str(path), "samples"
            )
