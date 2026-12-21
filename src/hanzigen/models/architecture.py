"""The JSON that describes a model: built in, or a file of your own."""

import json
from importlib.resources import files
from typing import Any

BUILT_IN = "default"


def read_architecture(name: str, kind: str) -> dict[str, Any]:
    """The architecture of `kind` (`vqvae` or `unet`): the built-in one if `name`
    is `default`, otherwise the JSON file at that path."""
    if name == BUILT_IN:
        source = f"the built-in {kind} architecture"
        text = (files(__package__) / "architectures" / f"{kind}.json").read_text(
            encoding="utf-8"
        )
    else:
        source = name
        with open(name, encoding="utf-8") as file:
            text = file.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{source} is not valid JSON: {error}") from None
