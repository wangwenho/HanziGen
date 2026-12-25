"""Output locations. No other module builds output paths.

`<name>` is the name of the config file, without `.yaml`.

    outputs/<name>/
    ├── analyze/           written by `analyze`: coverage.json and character lists
    ├── splits/            train.txt, val.txt, split.json
    ├── model/             everything needed to draw glyphs, one folder per stage
    │   ├── vqvae/         weights, config.json, latent.json, training.json
    │   └── ldm/           weights, config.json, training.json
    ├── glyphs/            png/, svg/, generation.json, vectorization.json
    ├── fonts/             written by `package`
    ├── evaluate/          written by `evaluate`: metrics.json, gen/, gt/
    └── train/             checkpoints of the trainings
        ├── vqvae/         best.ckpt, last.ckpt, previews/, training.json
        └── ldm/           best.ckpt, last.ckpt, previews/, training.json
    mlflow/                experiment tracking of every name: mlflow.db, artifacts/

Files the program writes are JSON; YAML is for the settings you write.
`config.json` is diffusers' description of the model's shape; `training.json` is
the settings it was trained with. The one in `train/` is written when a stage
starts; the copy next to the model is written when it finishes.
"""

from dataclasses import dataclass
from pathlib import Path

OUTPUT_ROOT = Path("outputs")
MLFLOW_DIR = Path("mlflow")
MLFLOW_URI = f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}"
MLFLOW_ARTIFACTS = MLFLOW_DIR / "artifacts"

WEIGHTS_FILE = "diffusion_pytorch_model.safetensors"
LATENT_FILE = "latent.json"
_RECORD = "training.json"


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

    @property
    def weights(self) -> Path:
        return self.model / WEIGHTS_FILE

    @property
    def latent(self) -> Path:
        """The spread of the latent space, next to the VQ-VAE it was measured on."""
        return self.model / LATENT_FILE

    @property
    def checkpoint(self) -> Path:
        """The last epoch, which a training continues from."""
        return self.work / "last.ckpt"

    @property
    def best(self) -> Path:
        """The best epoch, which the model is exported from."""
        return self.work / "best.ckpt"

    @property
    def previews(self) -> Path:
        return self.work / "previews"


@dataclass(frozen=True)
class RunPaths:
    name: str
    root: Path = OUTPUT_ROOT

    @property
    def _run(self) -> Path:
        return self.root / self.name

    @property
    def analyze_dir(self) -> Path:
        return self._run / "analyze"

    @property
    def model_dir(self) -> Path:
        return self._run / "model"

    @property
    def glyphs_dir(self) -> Path:
        return self._run / "glyphs"

    @property
    def png_dir(self) -> Path:
        return self.glyphs_dir / "png"

    @property
    def svg_dir(self) -> Path:
        return self.glyphs_dir / "svg"

    @property
    def generation_record(self) -> Path:
        return self.glyphs_dir / "generation.json"

    @property
    def vectorization_record(self) -> Path:
        return self.glyphs_dir / "vectorization.json"

    @property
    def evaluate_dir(self) -> Path:
        return self._run / "evaluate"

    @property
    def metrics_file(self) -> Path:
        return self.evaluate_dir / "metrics.json"

    def evaluate_images(self, kind: str) -> Path:
        """The drawn (`gen`) or the real (`gt`) validation glyphs."""
        return self.evaluate_dir / kind

    @property
    def fonts_dir(self) -> Path:
        return self._run / "fonts"

    @property
    def splits_dir(self) -> Path:
        return self._run / "splits"

    @property
    def split_record(self) -> Path:
        return self.splits_dir / "split.json"

    def split_file(self, split: str) -> Path:
        return self.splits_dir / f"{split}.txt"

    def stage(self, stage: str) -> StagePaths:
        return StagePaths(self.model_dir / stage, self._run / "train" / stage)
