"""The settings file `init` writes: every setting with its default, and no
comments; `hanzigen <command> --help` explains them.

`configs/template.yaml` is a copy for reading, and a test fails when it falls
behind. Refresh it with `uv run python -m hanzigen.cli.template`.
"""

from pathlib import Path
from typing import Any

import yaml

from hanzigen.config import Config


class _Dumper(yaml.SafeDumper):
    """Sections as blocks; lists of numbers on one line, of paths one per line."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        super().increase_indent(flow, False)  # indent the items of a block list


_Dumper.add_representer(
    list,
    lambda dumper, value: dumper.represent_sequence(
        "tag:yaml.org,2002:seq",
        value,
        flow_style=not any(isinstance(item, str) for item in value),
    ),
)


def render_template() -> str:
    """The text of a new settings file. The name of a run is that of its file, so
    it is not in it."""
    content = Config().model_dump(mode="json", exclude={"name"})
    # One document per setting, so that a blank line separates them.
    return "\n".join(_dump({key: value}) for key, value in content.items())


def _dump(content: dict[str, Any]) -> str:
    return yaml.dump(
        content,
        Dumper=_Dumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        width=10**6,
    )


if __name__ == "__main__":
    path = Path("configs/template.yaml")
    path.write_text(render_template(), encoding="utf-8")
    print(f"Wrote {path}")
