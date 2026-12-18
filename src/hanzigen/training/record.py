"""Remember the settings a stage was trained with, and refuse to mix them.

The YAML file stays the only source of settings; records are only compared.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from hanzigen.config import Config
from hanzigen.fonts.stack import FontStack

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
# Settings of a stage that do not change its result. `architecture` is a path:
# what the file says is compared instead.
FREE = ("architecture", "num_workers", "sample_every")


def make_record(config: Config, stage: str, **extra: Any) -> dict[str, Any]:
    """The settings of `config`, the content of the files it points to for
    `stage`, and anything else that must not change."""
    architecture = getattr(config, stage).architecture
    content = json.loads(architecture.read_text(encoding="utf-8"))
    files = {"architecture": content, "font_files": font_files(config)}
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


def vqvae_fingerprint(model: Path) -> str:
    """Of the weights and the latent spread a U-Net is trained with."""
    weights = model / "diffusion_pytorch_model.safetensors"
    return fingerprint(weights, model / "latent.json")


def save_record(record: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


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
    recorded = yaml.safe_load(path.read_text(encoding="utf-8"))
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
