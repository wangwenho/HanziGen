"""The diffusers JSON that describes each model, in `architectures/`.

Not a setting: to try another architecture, edit the file. What a model was
trained with is recorded with it, so it is never continued with another one.
"""

import json
import math
from pathlib import Path
from typing import Any

ARCHITECTURES = Path(__file__).parent / "architectures"


def read_architecture(kind: str) -> dict[str, Any]:
    """The architecture of the model of a stage, `vqvae` or `ldm`."""
    path = ARCHITECTURES / f"{kind}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from None


def size_step() -> int:
    """`data.image_size` has to be a multiple of this: the VQ-VAE halves the image
    once between each two of its blocks, and the U-Net halves the latent again."""
    return math.prod(
        2 ** (len(read_architecture(kind)["down_block_types"]) - 1)
        for kind in ("vqvae", "ldm")
    )
