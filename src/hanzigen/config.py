"""Configuration schema.

This is the only place where settings are defined. pydantic validates them, and
tyro turns every field (and its docstring) into a command-line flag.
"""

from pathlib import Path
from typing import Annotated, Any, Literal, get_args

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

# A region, a standard or a single level. See charsets/registry.py.
Charset = Literal[
    "unicode",
    "unicode/core2020",
    "unicode/core2020/all",
    "unicode/unihan",
    "unicode/unihan/basic",
    "unicode/unihan/ext_a",
    "unicode/unihan/ext_b",
    "unicode/unihan/ext_c",
    "unicode/unihan/ext_d",
    "unicode/unihan/ext_e",
    "unicode/unihan/ext_f",
    "unicode/unihan/ext_g",
    "unicode/unihan/ext_h",
    "unicode/unihan/ext_i",
    "unicode/unihan/ext_j",
    "unicode/unihan/compat",
    "unicode/unihan/compat_supp",
    "tw",
    "tw/big5",
    "tw/big5/l1",
    "tw/big5/l2",
    "tw/moe",
    "tw/moe/l1",
    "tw/moe/l2",
    "tw/moe/l3",
    "tw/jf7000",
    "tw/jf7000/base",
    "tw/jf7000/ext_taiwan",
    "tw/jf7000/ext_naming",
    "tw/jf7000/ext_cantonese",
    "tw/jf7000/ext_japan",
    "cn",
    "cn/gb2312",
    "cn/gb2312/l1",
    "cn/gb2312/l2",
    "cn/tgh",
    "cn/tgh/l1",
    "cn/tgh/l2",
    "cn/tgh/l3",
    "hk",
    "hk/big5",
    "hk/big5/l1",
    "hk/big5/l2",
    "hk/hkscs",
    "hk/hkscs/all",
    "jp",
    "jp/jis",
    "jp/jis/l1",
    "jp/jis/l2",
    "jp/jis/l3",
    "jp/jis/l4",
    "jp/joyo",
    "jp/joyo/all",
    "jp/jinmeiyo",
    "jp/jinmeiyo/all",
    "kr",
    "kr/ksx1001",
    "kr/ksx1001/all",
    "kr/edu",
    "kr/edu/all",
]


class Section(BaseModel):
    """Base class of every config section."""

    # Reject unknown keys, so a typo in the YAML file is not silently ignored.
    model_config = ConfigDict(extra="forbid")


class FontConfig(Section):
    target: Path
    """Target font: a directory or a single font file."""
    reference: Path = Path("data/fonts/jigmo")
    """Reference font: a directory or a single font file. `hanzigen fetch`
    downloads Jigmo to the default location."""
    vertical_center: float | None = None
    """Height of the target font, in font units, to place in the middle of the
    image. Defaults to the middle of the typographic ascender and descender."""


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

    charset: Annotated[list[Charset | FilePath], Field(min_length=1)] = [
        "unicode/core2020"
    ]
    """Characters the font should have; `generate` draws the missing ones. One or
    more presets, or text files with one character per line."""
    batch_size: PositiveInt = 16
    """Number of glyphs generated at once. Lower it if you run out of memory."""
    sample_steps: PositiveInt = 50
    """Number of DDIM sampling steps."""
    seed: int = 2025

    @field_validator("charset", mode="wrap")
    @classmethod
    def parse_charset(cls, value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        # Allow `charset: jp` as a shorthand for a list with one item.
        if isinstance(value, str | Path):
            value = [value]
        # The default error for a union is hard to read, so replace it.
        try:
            return handler(value)
        except ValueError:
            presets = ", ".join(get_args(Charset))
            raise ValueError(
                f"each item must be an existing file or one of: {presets}"
            ) from None


class Config(Section):
    """One file per font, covering every step."""

    name: str = Field(pattern=r"^[^/\\]+$")
    """Name of the output directory."""
    font: FontConfig
    data: DataConfig = Field(default_factory=DataConfig)
    vqvae: VQVAEConfig = Field(default_factory=VQVAEConfig)
    ldm: LDMConfig = Field(default_factory=LDMConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)


def load_config(path: Path) -> Config:
    """Load a YAML file. Omitted fields keep their defaults."""
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
