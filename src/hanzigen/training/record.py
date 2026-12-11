"""Remember the settings a stage was trained with, and refuse to mix them.

The YAML file stays the only source of settings; records are only compared.
"""

from pathlib import Path
from typing import Any

import yaml

from hanzigen.config import Config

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


def save_record(config: Config, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
    path.write_text(text, encoding="utf-8")


def check_record(
    config: Config, path: Path, stage: str, fields: tuple[str, ...] = SHARED
) -> None:
    recorded = yaml.safe_load(path.read_text(encoding="utf-8"))
    current = config.model_dump(mode="json")
    differences = [
        f"  {field} is {_get(current, field)}, "
        f"but {stage} was trained with {_get(recorded, field)}"
        for field in fields
        if _get(current, field) != _get(recorded, field)
    ]
    if differences:
        raise ValueError(
            "\n".join(
                [
                    "the settings do not match the earlier training:",
                    *differences,
                    f"Change them back, or train {stage} again.",
                ]
            )
        )


def _get(settings: dict, field: str) -> Any:
    section, key = field.split(".")
    return settings[section][key]
