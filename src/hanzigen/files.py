"""Writing files that are never left half written."""

import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def written_whole(path: Path) -> Generator[Path]:
    """Write to the path given, which becomes `path` when the block ends. If
    the program stops before that, `path` keeps what it had: a record or a glyph
    that is there is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    yield partial
    partial.replace(path)


def remove_unfinished(folder: Path) -> None:
    """Delete what an earlier run that was stopped left half written."""
    for partial in folder.glob("*.part"):
        partial.unlink()


def write_json(path: Path, content: Any) -> None:
    with written_whole(path) as partial:
        partial.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
