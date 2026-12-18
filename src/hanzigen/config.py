"""Every setting is defined here.

pydantic validates the values, and tyro turns each field and its docstring into
a command-line flag.
"""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
)

from hanzigen.charsets.registry import PRESETS


class Section(BaseModel):
    # A typo in the YAML file is an error instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")


class FontConfig(Section):
    target: Path
    """Target font: a directory or a single font file."""
    reference: Path = Path("data/fonts/jigmo")
    """Reference font. `hanzigen fetch` downloads Jigmo to the default path."""


class DataConfig(Section):
    img_size: PositiveInt = 512
    """Width and height of glyph images, in pixels."""
    padding: NonNegativeFloat = 0.10
    """Margin around the em box, as a fraction of its size."""
    vertical_center: float | None = None
    """Height, in target font units, to place in the middle of the image.
    Defaults to the middle of the typographic ascender and descender."""
    split_ratios: tuple[PositiveFloat, PositiveFloat] = (0.8, 0.2)
    """Train and validation ratios. They must add up to 1."""
    split_seed: int = 2027

    @field_validator("split_ratios")
    @classmethod
    def _add_up_to_one(cls, value: tuple[float, float]) -> tuple[float, float]:
        if abs(sum(value) - 1) > 1e-6:
            raise ValueError(f"ratios must add up to 1, got {sum(value):g}")
        return value


class HardwareConfig(Section):
    """How training runs. It does not change the result."""

    gpu: NonNegativeInt = 0
    """Which GPU to use, counting from 0."""
    compile: bool = False
    """Compile the U-Net with torch.compile (stage 2)."""


class TrainConfig(Section):
    architecture: Path
    """Model architecture: a diffusers JSON file."""
    batch_size: PositiveInt
    epochs: PositiveInt
    lr: PositiveFloat
    precision: Literal["16-mixed", "bf16-mixed", "32-true"] = "bf16-mixed"
    """Mixed precision saves GPU memory. 16-mixed can make the VQ-VAE diverge."""
    num_workers: NonNegativeInt = 4
    """Processes that render glyphs."""
    sample_every: PositiveInt = 5
    """Save a grid of sample glyphs every this many epochs."""
    seed: int = 2027
    """Fixes the initial weights, the order of the data and the noise."""


class VQVAEConfig(TrainConfig):
    architecture: Path = Path("configs/models/vqvae.json")
    batch_size: PositiveInt = 8
    epochs: PositiveInt = 100
    lr: PositiveFloat = 1e-3


class LDMConfig(TrainConfig):
    architecture: Path = Path("configs/models/unet.json")
    batch_size: PositiveInt = 16
    epochs: PositiveInt = 200
    lr: PositiveFloat = 3e-4
    score_every: PositiveInt = 10
    """Draw the validation glyphs and compute LPIPS every this many epochs. The
    best of these is the model that is kept."""
    ema_decays: list[Annotated[float, Field(gt=0, lt=1)]] = []
    """Also keep exponential moving averages of the U-Net weights with these decays
    (for example 0.999 0.9999), draw and score them next to the raw weights, and
    save the best of each as `model_ema<decay>`. Empty: no average."""


class InferenceConfig(Section):
    """Used by `generate`."""

    charset: Annotated[list[str], Field(min_length=1)] = ["unicode/core2020"]
    """Characters the font should have: preset names or text files with one
    character per line. `generate` draws the missing ones."""
    chars: str = ""
    """Draw exactly these characters instead, for example to try a model."""
    batch_size: PositiveInt = 16
    """Glyphs generated at once. Lower it if you run out of memory."""
    sample_steps: PositiveInt = 50
    """Number of DDIM sampling steps."""
    seed: int = 2027

    @field_validator("charset", mode="before")
    @classmethod
    def _allow_a_single_name(cls, value: object) -> object:
        return [value] if isinstance(value, str) else value

    @field_validator("charset")
    @classmethod
    def _presets_or_files(cls, value: list[str]) -> list[str]:
        for item in value:
            if item not in PRESETS and not Path(item).is_file():
                raise ValueError(
                    f"{item!r} is neither a file nor a preset such as jp, jp/jis "
                    "or jp/jis/l1 (`hanzigen analyze` lists them all)"
                )
        return value


class VectorizeConfig(Section):
    """Used by `vectorize`: how the outlines are traced."""

    threshold: Annotated[int, Field(ge=1, le=255)] = 128
    """Grey level below which a pixel is ink. Higher makes strokes bolder."""
    speck_size: NonNegativeFloat = 4
    """Drop specks smaller than this many pixels across."""
    corner_angle: Annotated[float, Field(gt=0, le=180)] = 30
    """Turns of at least this many degrees are sharp corners; gentler ones are
    smoothed."""
    tolerance: PositiveFloat = 0.25
    """Largest distance, in pixels, of an outline from the edge in the image.
    Smaller follows the image more closely and keeps more of its unevenness."""
    min_line: PositiveFloat = 12
    """Shortest stretch, in pixels, that is taken to be a straight line."""
    num_workers: NonNegativeInt = 8
    """Processes that trace glyphs."""


class EvaluateConfig(Section):
    """Used by `evaluate`."""

    splits: Annotated[list[Literal["train", "val"]], Field(min_length=1)] = [
        "train",
        "val",
    ]
    """Which glyphs to score; each set is reported on its own."""
    batch_size: PositiveInt = 16
    sample_steps: PositiveInt = 50
    seed: int = 0
    """0 is the noise training scores with."""
    worst: PositiveInt = 16
    """Glyphs of the highest LPIPS shown in `worst.png`."""


class PackageConfig(Section):
    """Used by `package`."""

    family_name: str = ""
    """Family name of the new font. Empty: the name of the target font followed by
    HanziGen. Some licenses reserve the original name: then choose another."""
    curve_error: PositiveFloat = 1.0
    """Largest distance, in font units, between a traced curve and the TrueType
    one. Smaller follows the outline more closely and makes a larger file."""


class Config(Section):
    """One file per font, covering every step."""

    name: str = Field(pattern=r"^[^/\\]+$")
    """Name of the output directory."""
    font: FontConfig
    data: DataConfig = Field(default_factory=DataConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    vqvae: VQVAEConfig = Field(default_factory=VQVAEConfig)
    ldm: LDMConfig = Field(default_factory=LDMConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    vectorize: VectorizeConfig = Field(default_factory=VectorizeConfig)
    package: PackageConfig = Field(default_factory=PackageConfig)
    evaluate: EvaluateConfig = Field(default_factory=EvaluateConfig)


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
