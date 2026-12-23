"""The settings file `init` writes: every setting of `Config` with its default,
and no comments; `hanzigen <command> --help` explains them.

`configs/template.yaml` is a copy for reading, and a test fails when it falls
behind. Refresh it with `python -m hanzigen.cli.template`.
"""

from pathlib import Path
from typing import Any

import yaml

from hanzigen.config import Config


class _Dumper(yaml.SafeDumper):
    """Sections as blocks, lists on one line."""


_Dumper.add_representer(
    list,
    lambda dumper, value: dumper.represent_sequence(
        "tag:yaml.org,2002:seq", value, flow_style=True
    ),
)


def render_template(name: str, target: str) -> str:
    """The settings file of the font at `target`, called `name`."""
    config = Config.model_validate({"name": name, "font": {"target": target}})
    # One document per setting, so that a blank line separates them.
    return "\n".join(
        _dump({key: value}) for key, value in config.model_dump(mode="json").items()
    )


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
    template = render_template("target-font", "data/fonts/target-font")
    path.write_text(template, encoding="utf-8")
    print(f"Wrote {path}")
