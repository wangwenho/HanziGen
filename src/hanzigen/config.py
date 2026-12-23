"""Every setting is defined here.

pydantic validates the values and tyro turns each field into a command-line flag.
The one-line docstring under a field, and the one of its section, are its only
documentation: `--help` shows them. A `#` comment next to a field would show up
there too, so there are none.
"""

import re
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

from hanzigen.charsets import CHARSETS_DIR, lists_in
from hanzigen.models.architecture import size_step
from hanzigen.seeds import SCORE_SEED


def _file_name(value: str) -> str:
    value = value.strip()
    if value in ("", ".", "..") or re.search(r'[\\/:*?"<>|\x00-\x1f]', value):
        raise ValueError(
            f'this names a file or folder: not empty, without \\ / : * ? " < > |, '
            f"got {value!r}"
        )
    return value


FileName = Annotated[str, AfterValidator(_file_name)]


class Section(BaseModel):
    """A group of settings; a misspelled one is an error, not ignored."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)


class FontConfig(Section):
    """The fonts."""

    target: Path
    """The font to complete: a font file, or a folder that holds it."""
    reference: Path = Path("data/fonts/jigmo")
    """The font that gives each character its structure."""


class DataConfig(Section):
    """The glyph images."""

    img_size: PositiveInt = 512
    """Width and height of the glyph images in pixels, a multiple of 64."""
    padding: NonNegativeFloat = 0.10
    """Margin around the em box, as a fraction of its size."""
    split_ratios: tuple[PositiveFloat, PositiveFloat] = (0.8, 0.2)
    """Shares of characters for training and validation, adding up to 1."""
    split_seed: int = 2027
    """Seed that decides which characters are for training and validation."""

    @field_validator("img_size")
    @classmethod
    def _the_models_can_halve_it(cls, value: int) -> int:
        step = size_step()
        if value % step:
            raise ValueError(
                f"img_size must be a multiple of {step}, which the models halve "
                f"it by, got {value}"
            )
        return value

    @field_validator("split_ratios")
    @classmethod
    def _add_up_to_one(cls, value: tuple[float, float]) -> tuple[float, float]:
        if abs(sum(value) - 1) > 1e-6:
            raise ValueError(f"ratios must add up to 1, got {sum(value):g}")
        return value


class HardwareConfig(Section):
    """Devices and speed; none of these changes the result."""

    gpus: Annotated[list[NonNegativeInt], Field(min_length=1)] = [0]
    """GPUs to use, from 0; training uses all of them, other steps the first."""
    save_memory: bool = False
    """Use less GPU memory in stage 1, at the cost of speed."""
    compile: bool = True
    """Compile the U-Net of stage 2 with torch.compile to train faster."""
    num_workers: NonNegativeInt = 4
    """Worker processes that render glyphs and trace outlines."""

    @field_validator("gpus", mode="before", json_schema_input_type=int | list[int])
    @classmethod
    def _allow_a_single_gpu(cls, value: object) -> object:
        return [value] if isinstance(value, int) else value

    @field_validator("gpus")
    @classmethod
    def _each_gpu_once(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError(f"a GPU can be listed once, got {value}")
        return value


class TrainConfig(Section):
    """What both training stages have in common."""

    batch_size: PositiveInt
    """Glyphs per training step, across all GPUs."""
    epochs: PositiveInt
    """Passes over the training glyphs."""
    lr: PositiveFloat
    """Initial learning rate."""
    min_lr: PositiveFloat = 1e-6
    """Final learning rate of the cosine schedule."""
    grad_clip: NonNegativeFloat = 1.0
    """Largest gradient norm; 0 never clips."""
    precision: Literal["16-mixed", "bf16-mixed", "32-true"] = "bf16-mixed"
    """Numeric precision of training."""
    seed: int = 2027
    """Seed of the initial weights, the data order and the noise."""
    preview_every: PositiveInt = 10
    """Save a preview grid every this many epochs."""


class VQVAEConfig(TrainConfig):
    """Stage 1, the VQ-VAE: learns to compress and restore glyph images."""

    batch_size: PositiveInt = 8
    """Glyphs per training step, across all GPUs."""
    epochs: PositiveInt = 100
    """Passes over the training glyphs."""
    lr: PositiveFloat = 1e-3
    """Initial learning rate."""
    commitment_cost: PositiveFloat = 0.25
    """Weight of the commitment loss (beta in the VQ-VAE paper)."""


class LDMConfig(TrainConfig):
    """Stage 2, the U-Net: learns to draw glyphs in the style of the font."""

    batch_size: PositiveInt = 16
    """Glyphs per training step, across all GPUs."""
    epochs: PositiveInt = 200
    """Passes over the training glyphs."""
    lr: PositiveFloat = 3e-4
    """Initial learning rate."""
    score_every: PositiveInt = 10
    """Compute LPIPS every this many epochs; the best model is kept."""
    score_batch_size: PositiveInt = 16
    """Glyphs drawn at once when scoring."""
    sample_steps: PositiveInt = 50
    """DDIM steps of the previews and the score."""
    timesteps: PositiveInt = 1000
    """Steps of the diffusion noising process."""
    beta_start: PositiveFloat = 0.00085
    """Noise added at the first step of the sigmoid schedule."""
    beta_end: PositiveFloat = 0.012
    """Noise added at the last step."""

    @model_validator(mode="after")
    def _noise_rises(self) -> Self:
        if self.beta_start >= self.beta_end:
            raise ValueError("beta_start must be smaller than beta_end")
        return self


class EvaluateConfig(Section):
    """Scoring the model on the validation glyphs; not part of `run`."""

    batch_size: PositiveInt = 16
    """Glyphs drawn at once."""
    sample_steps: PositiveInt = 50
    """DDIM steps."""
    seed: int = SCORE_SEED
    """Seed of the noise each glyph starts from."""
    fid_features: Literal[64, 192, 768, 2048] = 2048
    """Size of the Inception features of the FID."""


class GenerateConfig(Section):
    """Drawing the missing glyphs."""

    charset: Path = CHARSETS_DIR / "unicode" / "core2020"
    """Characters wanted: a .txt list or a folder of them, as in data/charsets/."""
    batch_size: PositiveInt = 16
    """Glyphs drawn at once."""
    sample_steps: PositiveInt = 50
    """DDIM steps."""
    seed: int = 2027
    """Seed of the noise each glyph starts from."""

    @field_validator("charset")
    @classmethod
    def _a_list_or_a_folder(cls, value: Path) -> Path:
        lists_in(value)  # raises if there is no list
        return value


class VectorizeConfig(Section):
    """Tracing the glyph images into outlines."""

    threshold: Annotated[int, Field(ge=1, le=255)] = 128
    """Grey level below which a pixel is ink."""
    speck_size_px: NonNegativeFloat = 4
    """Drop specks smaller than this many pixels across."""
    tolerance_px: PositiveFloat = 0.5
    """Largest distance of an outline from the edge in the image, in pixels."""


class PackageConfig(Section):
    """The new font."""

    family_name: FileName = "my-font"
    """Family name and file name of the new font."""
    curve_error_units: PositiveFloat = 1.0
    """Largest error of the TrueType curves, in font units."""


class Config(Section):
    """The settings of one run."""

    name: FileName
    """Names the output folder outputs/<name>/ and the MLflow experiment."""
    font: FontConfig
    data: DataConfig = Field(default_factory=DataConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    vqvae: VQVAEConfig = Field(default_factory=VQVAEConfig)
    ldm: LDMConfig = Field(default_factory=LDMConfig)
    evaluate: EvaluateConfig = Field(default_factory=EvaluateConfig)
    generate: GenerateConfig = Field(default_factory=GenerateConfig)
    vectorize: VectorizeConfig = Field(default_factory=VectorizeConfig)
    package: PackageConfig = Field(default_factory=PackageConfig)

    @model_validator(mode="after")
    def _batches_split_between_gpus(self) -> Self:
        gpus = len(self.hardware.gpus)
        for name in ("vqvae", "ldm"):
            batch_size = getattr(self, name).batch_size
            if batch_size % gpus:
                raise ValueError(
                    f"{name}.batch_size is {batch_size}, which {gpus} GPUs "
                    "(hardware.gpus) cannot share evenly"
                )
        return self

    @model_validator(mode="after")
    def _steps_fit_the_noising_process(self) -> Self:
        for name in ("ldm", "evaluate", "generate"):
            steps = getattr(self, name).sample_steps
            if steps > self.ldm.timesteps:
                raise ValueError(
                    f"{name}.sample_steps is {steps}, more than the "
                    f"{self.ldm.timesteps} ldm.timesteps"
                )
        return self


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
