"""Output locations. No other module builds output paths."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StagePaths:
    """Everything one training stage writes."""

    directory: Path

    @property
    def record(self) -> Path:
        return self.directory / "config.yaml"

    @property
    def model(self) -> Path:
        return self.directory / "model"

    def ema_model(self, decay: float) -> Path:
        """The best moving average of the weights, saved next to `model`."""
        return self.directory / f"model_ema{decay:g}"

    @property
    def checkpoint(self) -> Path:
        return self.directory / "last.ckpt"

    @property
    def samples(self) -> Path:
        return self.directory / "samples"


@dataclass(frozen=True)
class RunPaths:
    name: str
    root: Path = Path("outputs")

    @property
    def coverage_dir(self) -> Path:
        return self.root / self.name / "coverage"

    @property
    def splits_dir(self) -> Path:
        return self.root / self.name / "splits"

    def stage(self, stage: str) -> StagePaths:
        return StagePaths(self.root / self.name / stage)
