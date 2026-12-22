"""The settings file `init` writes, made from `Config`: every setting with its
default and its documentation as a comment.

`configs/template.yaml` is a copy for reading, and a test fails when it falls
behind. Refresh it with `python -m hanzigen.cli.template`.
"""

import inspect
import textwrap
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from hanzigen.config import Config

WIDTH = 80

HEADER = """\
# Settings of {name}: every one, with what it does and its default. A line you
# delete falls back to its default. Only `name` and `font.target` are required.
# Run every command in the HanziGen folder, where relative paths start, with the
# environment active: source .venv/bin/activate (Windows: .venv\\Scripts\\activate)
#
#   hanzigen init {target}
#       writes a file like this
#   hanzigen analyze --config configs/{name}.yaml   what the font is missing
#   hanzigen run --config configs/{name}.yaml       everything, to the font
#
# `run` is these steps, which can also be run one by one with the same --config.
# Each reads its own section below, and the settings they share:
#
#   train-vqvae  train-ldm  generate  vectorize  package
#
# `run` starts with a short summary of `analyze`, which has the full report of
# what the font lacks. `evaluate` scores the model; it is not part of `run`.
# Results are in outputs/{name}/; the font is in outputs/{name}/fonts/.
#
# Training that stops early continues when you run the same command again. A
# finished stage is skipped. To train it differently, use another `name`.
# The curves and preview images of the training:
#
#   mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
"""


def render_template(name: str, target: str) -> str:
    """The settings file of the font at `target`, called `name`."""
    config = Config.model_validate({"name": name, "font": {"target": target}})
    lines = _lines(Config, config.model_dump(mode="json"), indent=0)
    header = HEADER.format(name=name, target=target)
    return header + "\n" + "\n".join(lines).strip("\n") + "\n"


def _lines(model: type[BaseModel], values: dict[str, Any], indent: int) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    for name in _in_reading_order(model):
        field = model.model_fields[name]
        section = field.annotation
        is_section = isinstance(section, type) and issubclass(section, BaseModel)
        text = field.description or ""
        if field.is_required() and not is_section:
            text = f"Required. {text}"
        if is_section or indent == 0:
            lines.append("")
        lines += [f"{pad}# {line}".rstrip() for line in _wrap(text, WIDTH - indent)]
        if is_section:
            lines.append(f"{pad}{name}:")
            lines += _lines(section, values[name], indent + 2)
        else:
            lines.append(f"{pad}{name}: {_scalar(values[name])}")
    return lines


def _in_reading_order(model: type[BaseModel]) -> list[str]:
    """The fields a class lists itself first, then those it inherits: each
    training stage names its own settings before the shared ones."""
    own = inspect.get_annotations(model)
    return sorted(model.model_fields, key=lambda name: name not in own)


def _wrap(text: str, width: int) -> list[str]:
    """Wrap paragraphs; an indented line (a list) is kept as it is."""
    wrapped: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            wrapped.extend(textwrap.wrap(" ".join(paragraph), width - 2))
            paragraph.clear()

    for line in text.splitlines():
        if not line.strip():
            flush()
            wrapped.append("")
        elif line[0].isspace():
            flush()
            wrapped.append(line)
        else:
            paragraph.append(line.strip())
    flush()
    return wrapped


def _scalar(value: object) -> str:
    text = yaml.safe_dump(
        value, default_flow_style=True, allow_unicode=True, width=10**6
    )
    return text.strip().removesuffix("\n...")


if __name__ == "__main__":
    path = Path("configs/template.yaml")
    path.write_text(render_template("my-font", "data/fonts/my-font"), encoding="utf-8")
    print(f"Wrote {path}")
