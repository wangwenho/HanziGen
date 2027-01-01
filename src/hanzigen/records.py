"""Remember the settings a stage was trained with, and refuse to mix them.

The YAML file stays the only source of settings; records are only compared.
"""

import hashlib
from pathlib import Path
from typing import Any

from hanzigen.config import Config
from hanzigen.errors import StepNeeded
from hanzigen.files import read_json, write_json
from hanzigen.fonts.jigmo import ensure_reference
from hanzigen.fonts.stack import FontStack, open_target
from hanzigen.models.architecture import read_architecture
from hanzigen.paths import RunPaths, StagePaths

# Changing any of these makes a trained model meaningless.
SHARED = (
    "font.target",
    "font.reference",
    "data.image_size",
    "data.padding",
    "data.split_ratios",
    "data.split_seed",
)
# Settings a training may continue with: they leave the result as it is, or, like
# a smaller batch after running out of memory, only nudge it. The others would
# make the model another one, or be ignored in favour of the checkpoint's.
FREE = ("batch_size", "precision", "preview_every", "score_batch_size")
# What has to be as it was in training for the model to make sense.
TRAINED_WITH = (
    "font.target",
    "font.reference",
    "data.image_size",
    "data.padding",
    "font_files",
    "ldm.train_timesteps",
    "ldm.beta_start",
    "ldm.beta_end",
)


def make_record(config: Config, stage: str, **extra: Any) -> dict[str, Any]:
    """What must not change while or after `stage` is trained.

    Its settings, the architecture of its model, the fingerprints of its fonts, and
    anything `extra`.
    """
    settings = config.model_dump(mode="json", include={"name", "font", "data", stage})
    files = {
        "architecture": read_architecture(stage),
        "font_files": font_files(config),
    }
    return settings | files | extra


def font_files(config: Config) -> dict[str, str]:
    """Fingerprints, so a font replaced under the same path is noticed."""
    return {
        "target": fingerprint(*open_target(config.font.target).paths),
        "reference": fingerprint(*FontStack(config.font.reference).paths),
    }


def vqvae_fingerprint(stage: StagePaths) -> str:
    """Of the weights and the latent spread a U-Net is trained with."""
    return fingerprint(stage.weights, stage.latent)


def model_fingerprints(paths: RunPaths) -> dict[str, str]:
    """What tells which model drew the glyphs."""
    return {
        "unet_sha256": fingerprint(paths.stage("ldm").weights),
        "vqvae_sha256": vqvae_fingerprint(paths.stage("vqvae")),
    }


def check_glyphs(paths: RunPaths) -> None:
    """Raise unless the glyphs in `generate/` were drawn by the current models."""
    record = paths.glyph_model_record
    if not record.is_file():
        raise StepNeeded(
            f"no record of the model that drew {paths.generate_dir}", "generate"
        )
    if read_json(record) != model_fingerprints(paths):
        raise StepNeeded(
            f"the glyphs in {paths.generate_dir} were drawn by another model than "
            f"the one in {paths.run_dir}. Delete {paths.generate_dir} and "
            f"{paths.vectorize_dir} first.",
            "generate",
        )


def save_record(record: dict[str, Any], path: Path) -> None:
    write_json(path, record)


def stage_fields(record: dict[str, Any], stage: str) -> tuple[str, ...]:
    """Every setting that must stay the same to continue or keep a stage."""
    own = (f"{stage}.{key}" for key in record[stage] if key not in FREE)
    files = ("architecture", "font_files", "vqvae_sha256")
    extra = (key for key in files if key in record)
    return (*SHARED, *own, *extra)


def check_record(
    current: dict[str, Any],
    path: Path,
    stage: str,
    fields: tuple[str, ...],
    remedy: str,
) -> None:
    """Raise if `current` differs from the record in `path`.

    A field the record does not have, from before the setting existed, is not
    compared.
    """
    recorded = read_json(path)
    differences = [
        f"  {field} is {_get(current, field)}, "
        f"but {stage} was trained with {_get(recorded, field)}"
        for field in fields
        if _get(recorded, field) is not _MISSING
        and _get(current, field) != _get(recorded, field)
    ]
    if differences:
        raise ValueError(
            "\n".join(
                [
                    "the settings do not match the earlier training:",
                    *differences,
                    remedy,
                ]
            )
        )


def check_model(config: Config) -> None:
    """Raise unless both models are complete and fit `config`."""
    paths = RunPaths(config.name)
    vqvae_stage, unet_stage = paths.stage("vqvae"), paths.stage("ldm")
    if not (vqvae_stage.finished.is_file() and unet_stage.finished.is_file()):
        stage = "train-ldm" if vqvae_stage.finished.is_file() else "train-vqvae"
        raise StepNeeded(f"no finished model in {paths.run_dir}", stage)
    ensure_reference(config.font.reference)
    check_record(
        config.model_dump(mode="json") | {"font_files": font_files(config)},
        unet_stage.finished,
        "the model",
        TRAINED_WITH,
        "Change them back, or use another name and train again.",
    )
    trained = read_json(unet_stage.finished)
    if trained["vqvae_sha256"] != vqvae_fingerprint(vqvae_stage):
        raise StepNeeded(
            f"{vqvae_stage.model} is not the VQ-VAE that {unet_stage.model} was "
            f"trained with. Delete {unet_stage.folder} first.",
            "train-ldm",
        )


def fingerprint(*files: Path) -> str:
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


_MISSING = object()


def _get(settings: dict[str, Any], field: str) -> Any:
    value: Any = settings
    for key in field.split("."):
        value = value.get(key, _MISSING) if isinstance(value, dict) else _MISSING
    return value
