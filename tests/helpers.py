"""What several test modules share besides fixtures."""

import shutil
from collections.abc import Callable
from pathlib import Path

from hanzigen.cli import main

MakeFont = Callable[..., Path]
CHARACTERS = [ord(c) for c in "一二三四五六七八九十"]
MISSING = "百千"  # the reference font of `trained` has the first one only


def run(command: str, config: Path, *flags: str) -> int:
    return main([command, "--config", str(config), *flags])


def named(config: Path, name: str) -> Path:
    """A copy of `config` for another run."""
    return Path(shutil.copy(config, config.with_name(f"{name}.yaml")))


def drawn() -> list[str]:
    return sorted(p.name for p in Path("outputs/demo/generate").glob("*.png"))
