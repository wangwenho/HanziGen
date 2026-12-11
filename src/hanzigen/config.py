"""Configuration schema.

This is the only place where settings are defined. pydantic validates them, and
tyro turns every field (and its docstring) into a command-line flag.
"""

from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FilePath,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    ValidatorFunctionWrapHandler,
    field_validator,
)

Charset = Literal["core2020", "tw", "cn", "hk", "jp", "kr", "unicode"]


class Section(BaseModel):
    """Base class of every config section."""

    # Reject unknown keys, so a typo in the YAML file is not silently ignored.
    model_config = ConfigDict(extra="forbid")


class FontConfig(Section):
    target: Path
    """Target font: a directory or a single font file."""
    reference: str = "auto"
    """Reference font path, or "auto" to download Jigmo."""


class DataConfig(Section):
    img_size: PositiveInt = 512
    """Width and height of glyph images, in pixels."""
    padding: NonNegativeFloat = 0.10
    """Margin around the em box, as a fraction of its size."""
    split_ratios: tuple[PositiveFloat, PositiveFloat] = (0.8, 0.2)
    """Train and validation ratios. They must add up to 1."""
    split_seed: int = 2025

    @field_validator("split_ratios")
    @classmethod
    def ratios_add_up_to_one(cls, value: tuple[float, float]) -> tuple[float, float]:
        if abs(sum(value) - 1) > 1e-6:
            raise ValueError(f"ratios must add up to 1, got {sum(value):g}")
        return value


class TrainConfig(Section):
    """Settings shared by both training stages."""

    architecture: str = "default"
    """"default" or the path to a custom JSON file."""
    batch_size: PositiveInt
    epochs: PositiveInt
    lr: PositiveFloat


class VQVAEConfig(TrainConfig):
    batch_size: PositiveInt = 8
    epochs: PositiveInt = 100
    lr: PositiveFloat = 1e-3


class LDMConfig(TrainConfig):
    batch_size: PositiveInt = 16
    epochs: PositiveInt = 250
    lr: PositiveFloat = 5e-4


class InferenceConfig(Section):
    """Settings for sampling, used by `evaluate` and `generate`."""

    batch_size: PositiveInt = 16
    """Number of glyphs generated at once. Lower it if you run out of memory."""
    sample_steps: PositiveInt = 50
    """Number of DDIM sampling steps."""
    seed: int = 2025


class Config(Section):
    """One file per font, covering every step."""

    name: str = Field(pattern=r"^[^/\\]+$")
    """Name of the output directory."""
    font: FontConfig
    charset: Charset | FilePath = "core2020"
    """Target charset: a preset name, or a text file with one character per line."""
    data: DataConfig = Field(default_factory=DataConfig)
    vqvae: VQVAEConfig = Field(default_factory=VQVAEConfig)
    ldm: LDMConfig = Field(default_factory=LDMConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    @field_validator("charset", mode="wrap")
    @classmethod
    def explain_charset(cls, value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        # The default error for a union is hard to read, so replace it.
        try:
            return handler(value)
        except ValueError:
            presets = ", ".join(get_args(Charset))
            raise ValueError(f"must be one of {presets}, or an existing file") from None


def load_config(path: Path) -> Config:
    """Load a YAML file. Omitted fields keep their defaults."""
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
