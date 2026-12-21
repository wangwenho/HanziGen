"""Every setting is defined here.

pydantic validates the values and tyro turns each field into a command-line flag.
The docstring under a field is its documentation everywhere: `--help`, the JSON
Schema that editors use, and the complete settings file (see `template.py`).
"""

from pathlib import Path
from typing import Annotated, Literal, Self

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
    model_validator,
)

from hanzigen.charsets.registry import PRESETS
from hanzigen.models.architecture import BUILT_IN as BUILT_IN_ARCHITECTURE
from hanzigen.paths import RESERVED_NAMES


class Section(BaseModel):
    # A typo in the YAML file is an error instead of being silently ignored.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)


class FontConfig(Section):
    target: Path
    """Your font file, or a folder that holds it."""
    reference: Path = Path("data/fonts/jigmo")
    """Font that shows the model each character's structure: a font file or a
    folder. `hanzigen fetch` downloads Jigmo to the default location."""


class DataConfig(Section):
    img_size: PositiveInt = 512
    """Width and height of the glyph images, in pixels."""
    padding: NonNegativeFloat = 0.10
    """Margin around the em box, as a fraction of its size. Training tells you if
    it is too small for your font."""
    vertical_center: float | None = None
    """Height of your font, in font units, to place in the middle of the image.
    null uses the middle of the typographic ascender and descender. Set it only if
    glyphs come out too high or too low."""
    split_ratios: tuple[PositiveFloat, PositiveFloat] = (0.8, 0.2)
    """Share of characters used for training and for validation. Must add up to 1."""
    split_seed: int = 2027
    """Fixes which characters go to training and which to validation."""

    @field_validator("split_ratios")
    @classmethod
    def _add_up_to_one(cls, value: tuple[float, float]) -> tuple[float, float]:
        if abs(sum(value) - 1) > 1e-6:
            raise ValueError(f"ratios must add up to 1, got {sum(value):g}")
        return value


class HardwareConfig(Section):
    gpus: Annotated[list[NonNegativeInt], Field(min_length=1)] = [0]
    """Which GPUs to use, counting from 0. With several, training runs on all of
    them at once and every `batch_size` is the total, split evenly between them,
    so the result does not depend on how many there are. Every other step uses
    the first one."""
    save_memory: bool = False
    """true makes stage 1 recompute activations in the backward pass: about 60%
    less GPU memory (2.4 GB instead of 5.9 GB at batch 8), for about 30% more time.
    Turn it on if you run out of GPU memory."""
    compile: bool = True
    """Compile the U-Net of stage 2 with torch.compile: steps about 25% faster
    after half a minute of compiling at the start. It needs a C/C++ compiler on
    the machine; turn it off if that is a problem."""
    num_workers: NonNegativeInt = 4
    """Processes that render glyphs while the GPU trains, and that trace outlines
    in `vectorize`. Each GPU gets this many."""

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
    """What both training stages have in common. Each stage lists its own fields
    first, so the stage-specific ones are documented where their defaults are."""

    architecture: str
    batch_size: PositiveInt
    epochs: PositiveInt
    lr: PositiveFloat
    precision: Literal["16-mixed", "bf16-mixed", "32-true"] = "bf16-mixed"
    """bf16-mixed saves GPU memory. Use 32-true if your GPU does not support it.
    16-mixed can make the VQ-VAE diverge."""
    sample_every: PositiveInt = 5
    """Save a grid of sample glyphs every this many epochs. It shows as many
    glyphs as `batch_size`, the same ones every time."""
    seed: int = 2027
    """Fixes the initial weights, the order of the data and the noise."""
    min_lr: PositiveFloat = 1e-6
    """The learning rate falls from `lr` to this over all epochs, along a cosine."""
    grad_clip: NonNegativeFloat = 1.0
    """Gradients with a larger norm are scaled down to it. 0 never clips."""

    @field_validator("architecture")
    @classmethod
    def _built_in_or_a_file(cls, value: str) -> str:
        if value != BUILT_IN_ARCHITECTURE and not Path(value).is_file():
            raise ValueError(
                f"{value!r} is not `{BUILT_IN_ARCHITECTURE}` or a JSON file of yours"
            )
        return value


class VQVAEConfig(TrainConfig):
    architecture: str = BUILT_IN_ARCHITECTURE
    """`default`, or the path of a diffusers JSON file of yours to try another
    architecture."""
    batch_size: PositiveInt = 8
    """Glyphs per step. Lower it if you run out of GPU memory."""
    epochs: PositiveInt = 100
    """Passes over the training glyphs."""
    lr: PositiveFloat = 1e-3
    """Learning rate."""
    commitment_cost: PositiveFloat = 0.25
    """Weight of the commitment loss, which keeps the encoder close to the codebook
    (beta in the loss of the paper)."""


class LDMConfig(TrainConfig):
    architecture: str = BUILT_IN_ARCHITECTURE
    """`default`, or the path of a diffusers JSON file of yours to try another
    architecture."""
    batch_size: PositiveInt = 16
    """Glyphs per step. Lower it if you run out of GPU memory."""
    epochs: PositiveInt = 200
    """Passes over the training glyphs."""
    lr: PositiveFloat = 3e-4
    """Learning rate."""
    score_every: PositiveInt = 10
    """Draw the validation glyphs and compute LPIPS every this many epochs; the
    best of these is the model that is kept. About a minute each on an RTX 3090."""
    score_batch_size: PositiveInt = 16
    """Validation glyphs drawn at once when scoring. Only affects speed and memory."""
    sample_steps: PositiveInt = 50
    """DDIM steps of the sample grids and of the score."""
    timesteps: PositiveInt = 1000
    """Steps of the noising process that the U-Net learns to undo."""
    beta_start: PositiveFloat = 0.00085
    """Noise added at the first step. The noise per step rises from `beta_start`
    to `beta_end` along a sigmoid."""
    beta_end: PositiveFloat = 0.012
    """Noise added at the last step."""

    @model_validator(mode="after")
    def _noise_rises(self) -> Self:
        if self.beta_start >= self.beta_end:
            raise ValueError("beta_start must be smaller than beta_end")
        return self


class GenerateConfig(Section):
    charset: Annotated[list[str], Field(min_length=1)] = ["unicode/core2020"]
    """Which characters your font should have; the missing ones are drawn. You can
    decide after running `hanzigen analyze`, which shows what is missing from
    each. This does not affect training. A name without a file extension is built
    in; a path ending in .txt is your own list, one character per line. Several
    can be combined, for example [jp/jis/l1, my-chars.txt].

      unicode/core2020      common characters across all regions
      unicode/unihan        every Chinese character in Unicode
      unicode/unihan/basic  one Unicode block: basic, ext_a ... ext_j, compat,
                            compat_supp
      tw  cn  hk  jp  kr    everything used in one region
      tw/jf7000/base        justfont's 6,373 characters for Taiwan
      jp/jis  jp/jis/l1     a single standard, or one of its levels"""
    batch_size: PositiveInt = 16
    """Glyphs drawn at once. Only affects speed and memory."""
    sample_steps: PositiveInt = 50
    """DDIM steps. More are slower and may look better."""
    seed: int = 2027
    """Fixes the noise each glyph starts from."""

    @field_validator("charset", mode="before", json_schema_input_type=str | list[str])
    @classmethod
    def _allow_a_single_name(cls, value: object) -> object:
        return [value] if isinstance(value, str) else value

    @field_validator("charset")
    @classmethod
    def _presets_or_files(cls, value: list[str]) -> list[str]:
        for item in value:
            if Path(item).suffix:
                if not Path(item).is_file():
                    raise ValueError(f"{item!r} is not a file")
            elif item not in PRESETS:
                raise ValueError(
                    f"{item!r} is not a built-in charset such as jp, jp/jis or "
                    "jp/jis/l1 (`hanzigen analyze` lists them all). Your own list "
                    "is a path that ends in .txt"
                )
        return value


class VectorizeConfig(Section):
    threshold: Annotated[int, Field(ge=1, le=255)] = 128
    """Grey level (1-255) below which a pixel is ink. Higher makes strokes bolder."""
    speck_size: NonNegativeFloat = 4
    """Drop specks smaller than this many pixels across."""
    tolerance: PositiveFloat = 0.5
    """Largest distance, in pixels, of an outline from the edge in the image.
    Larger gives smoother outlines with fewer points; smaller follows the image
    more closely and keeps more of its unevenness."""


class EvaluateConfig(Section):
    splits: Annotated[list[Literal["train", "val"]], Field(min_length=1)] = [
        "train",
        "val",
    ]
    """Which glyphs to score, each reported on its own: train, val."""
    batch_size: PositiveInt = 16
    """Glyphs drawn at once. Only affects speed and memory."""
    sample_steps: PositiveInt = 50
    """DDIM steps."""
    seed: int = 0
    """Fixes the noise each glyph starts from. 0 is the noise the scores of the
    training start from, so the scores agree."""
    fid_features: Literal[64, 192, 768, 2048] = 2048
    """Size of the Inception features of the FID. 2048 is the usual FID, which
    needs thousands of glyphs; with fewer, a smaller size is steadier. Compare
    FIDs only when this and the glyphs are the same."""


class PackageConfig(Section):
    family_name: str = ""
    """Family name of the new font. Empty: the original name followed by HanziGen.
    Choose another name if the license of the font reserves the original one."""
    curve_error: PositiveFloat = 1.0
    """Largest distance, in font units, between a traced curve and the TrueType
    one. Smaller follows the outline more closely and makes a larger file."""


class Config(Section):
    name: str = Field(pattern=r"^[^/\\]+$")
    """Names the output folder, outputs/<name>/. Not `mlflow`: that folder keeps
    the experiment tracking of all names."""
    font: FontConfig
    """The fonts."""
    data: DataConfig = Field(default_factory=DataConfig)
    """Glyph images used for training."""
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    """How the steps run. Changing these does not change the result."""
    vqvae: VQVAEConfig = Field(default_factory=VQVAEConfig)
    """Stage 1: learns to compress and restore glyph images."""
    ldm: LDMConfig = Field(default_factory=LDMConfig)
    """Stage 2: learns to draw characters in the style of your font."""
    generate: GenerateConfig = Field(default_factory=GenerateConfig)
    """Drawing the missing characters."""
    vectorize: VectorizeConfig = Field(default_factory=VectorizeConfig)
    """Tracing the drawn glyphs into outlines. Lengths are in pixels of the image."""
    package: PackageConfig = Field(default_factory=PackageConfig)
    """Writing the new font."""
    evaluate: EvaluateConfig = Field(default_factory=EvaluateConfig)
    """Scoring the model (`evaluate`; not needed to make a font)."""

    @field_validator("name")
    @classmethod
    def _not_reserved(cls, value: str) -> str:
        if value in RESERVED_NAMES:
            raise ValueError(f"outputs/{value}/ is not for a font. Use another name")
        return value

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
        for name in ("ldm", "generate", "evaluate"):
            steps = getattr(self, name).sample_steps
            if steps > self.ldm.timesteps:
                raise ValueError(
                    f"{name}.sample_steps is {steps}, more than the "
                    f"{self.ldm.timesteps} ldm.timesteps"
                )
        return self


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
