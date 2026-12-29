"""Output locations. No other module builds output paths.

`<name>` is the name of the config file, without `.yaml`.

    outputs/<name>/        a folder per step, named after it
    ├── analyze/           coverage.json and character lists
    ├── splits/            train.txt, val.txt, split.json: made by the first training
    ├── vqvae/             `train-vqvae`
    │   ├── model/         what drawing reads: weights, config.json, latent.json
    │   ├── checkpoints/   to continue a training: best.ckpt, last.ckpt
    │   └── previews/
    ├── ldm/               `train-ldm`, laid out like vqvae/
    ├── evaluate/          metrics.json, val/ and train/ with generated/, target/
    ├── generate/          U+XXXX.png, model.json
    ├── vectorize/         U+XXXX.svg, settings.json
    └── package/           the new font
    mlflow/                experiment tracking of every name: mlflow.db, artifacts/

Files the program writes are JSON; YAML is for the settings you write.
`config.json` is diffusers' description of the model's shape; `training.json` is
the settings it was trained with. The one in `checkpoints/` is written when a
stage starts; the one in `model/` when it finishes.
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

    folder: Path

    @property
    def model(self) -> Path:
        return self.folder / "model"

    @property
    def checkpoints(self) -> Path:
        return self.folder / "checkpoints"

    @property
    def previews(self) -> Path:
        return self.folder / "previews"

    @property
    def started(self) -> Path:
        """The settings of a training that has started."""
        return self.checkpoints / _RECORD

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
        return self.checkpoints / "last.ckpt"

    @property
    def best(self) -> Path:
        """The best epoch, which the model is exported from."""
        return self.checkpoints / "best.ckpt"


@dataclass(frozen=True)
class RunPaths:
    name: str
    root: Path = OUTPUT_ROOT

    @property
    def run_dir(self) -> Path:
        return self.root / self.name

    @property
    def analyze_dir(self) -> Path:
        return self.run_dir / "analyze"

    @property
    def splits_dir(self) -> Path:
        return self.run_dir / "splits"

    @property
    def split_record(self) -> Path:
        return self.splits_dir / "split.json"

    def split_file(self, split: str) -> Path:
        return self.splits_dir / f"{split}.txt"

    def stage(self, stage: str) -> StagePaths:
        return StagePaths(self.run_dir / stage)

    @property
    def evaluate_dir(self) -> Path:
        return self.run_dir / "evaluate"

    @property
    def metrics_file(self) -> Path:
        return self.evaluate_dir / "metrics.json"

    def evaluate_images(self, split: str, kind: str) -> Path:
        """The `generated` or the `target` glyphs of `val` or `train`."""
        return self.evaluate_dir / split / kind

    @property
    def generate_dir(self) -> Path:
        return self.run_dir / "generate"

    @property
    def glyph_model_record(self) -> Path:
        """Which model drew the glyphs."""
        return self.generate_dir / "model.json"

    @property
    def vectorize_dir(self) -> Path:
        return self.run_dir / "vectorize"

    @property
    def vectorization_record(self) -> Path:
        return self.vectorize_dir / "settings.json"

    @property
    def package_dir(self) -> Path:
        return self.run_dir / "package"
