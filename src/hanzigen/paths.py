"""Output locations. No other module builds output paths.

    outputs/<name>/
    ├── splits/            train.txt, val.txt, split.yaml
    ├── model/             everything needed to draw glyphs
    │   ├── vqvae/         weights, latent.json, training.yaml
    │   ├── unet/          weights, training.yaml
    │   └── scheduler/
    ├── glyphs/            png/, svg/ and generation.yaml
    ├── fonts/             written by `package`
    ├── eval/              written by `evaluate`
    └── train/             only needed to continue a training
        ├── vqvae/         last.ckpt, samples/, training.yaml
        └── ldm/           last.ckpt, samples/, training.yaml

`training.yaml` in `train/` is written when a stage starts; the copy next to the
model is written when it finishes.
"""

from dataclasses import dataclass
from pathlib import Path

_MODEL_FOLDERS = {"vqvae": "vqvae", "ldm": "unet"}
_RECORD = "training.yaml"


@dataclass(frozen=True)
class StagePaths:
    """Everything one training stage writes."""

    model: Path
    work: Path

    @property
    def started(self) -> Path:
        """The settings of a training that has started."""
        return self.work / _RECORD

    @property
    def finished(self) -> Path:
        """The settings of a finished model. Its presence means it is complete."""
        return self.model / _RECORD

    def ema_model(self, decay: float) -> Path:
        """The best moving average of the weights, saved next to `model`."""
        return self.model.with_name(f"{self.model.name}_ema{decay:g}")

    @property
    def checkpoint(self) -> Path:
        return self.work / "last.ckpt"

    @property
    def samples(self) -> Path:
        return self.work / "samples"


@dataclass(frozen=True)
class RunPaths:
    name: str
    root: Path = Path("outputs")

    @property
    def coverage_dir(self) -> Path:
        return self.root / self.name / "coverage"

    @property
    def model_dir(self) -> Path:
        return self.root / self.name / "model"

    @property
    def glyphs_dir(self) -> Path:
        return self.root / self.name / "glyphs"

    @property
    def eval_dir(self) -> Path:
        return self.root / self.name / "eval"

    @property
    def fonts_dir(self) -> Path:
        return self.root / self.name / "fonts"

    @property
    def splits_dir(self) -> Path:
        return self.root / self.name / "splits"

    def stage(self, stage: str) -> StagePaths:
        run = self.root / self.name
        return StagePaths(run / "model" / _MODEL_FOLDERS[stage], run / "train" / stage)
