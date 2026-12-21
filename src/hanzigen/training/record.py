"""Remember the settings a stage was trained with, and refuse to mix them.

The YAML file stays the only source of settings; records are only compared.
"""

import hashlib
from pathlib import Path
from typing import Any

from hanzigen.config import Config
from hanzigen.files import read_json, write_json
from hanzigen.fonts.jigmo import check_reference
from hanzigen.fonts.stack import FontStack
from hanzigen.models.architecture import read_architecture
from hanzigen.paths import MODEL_FOLDERS, RunPaths, StagePaths

# Changing any of these makes a trained model meaningless.
SHARED = (
    "font.target",
    "font.reference",
    "data.img_size",
    "data.padding",
    "data.vertical_center",
    "data.split_ratios",
    "data.split_seed",
)
# Settings of a stage that do not change its result. `architecture` is a name or
# a path: what the architecture says is compared instead.
FREE = ("architecture", "sample_every")
# What has to be as it was in training for the model to make sense.
TRAINED_WITH = (
    "font.target",
    "font.reference",
    "data.img_size",
    "data.padding",
    "data.vertical_center",
    "font_files",
)


def make_record(config: Config, stage: str, **extra: Any) -> dict[str, Any]:
    """The settings of `config`, the content of the files it points to for
    `stage`, and anything else that must not change."""
    architecture = read_architecture(
        getattr(config, stage).architecture, MODEL_FOLDERS[stage]
    )
    files = {"architecture": architecture, "font_files": font_files(config)}
    return config.model_dump(mode="json") | files | extra


def font_files(config: Config) -> dict[str, str]:
    """Fingerprints, so a font replaced under the same path is noticed."""
    return {
        role: fingerprint(*FontStack(path).paths)
        for role, path in (
            ("target", config.font.target),
            ("reference", config.font.reference),
        )
    }


def vqvae_fingerprint(stage: StagePaths) -> str:
    """Of the weights and the latent spread a U-Net is trained with."""
    return fingerprint(stage.weights, stage.latent)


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
    """Raise if `current` differs from the record in `path`. A field the record
    does not have, from before the setting existed, is not compared."""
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
    """Raise unless `model/` is complete and was trained with these fonts and
    rendering settings."""
    paths = RunPaths(config.name)
    vqvae_stage, unet_stage = paths.stage("vqvae"), paths.stage("ldm")
    if not (vqvae_stage.finished.is_file() and unet_stage.finished.is_file()):
        raise FileNotFoundError(
            f"no finished model in {paths.model_dir}. Run train-vqvae and "
            "train-ldm first."
        )
    check_reference(config.font.reference)
    check_record(
        config.model_dump(mode="json") | {"font_files": font_files(config)},
        unet_stage.finished,
        "the model",
        TRAINED_WITH,
        "Change them back, or use another name and train again.",
    )
    trained = read_json(unet_stage.finished)
    if trained["vqvae_sha256"] != vqvae_fingerprint(vqvae_stage):
        raise ValueError(
            f"{vqvae_stage.model} is not the VQ-VAE that {unet_stage.model} was "
            "trained with."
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
