"""The preview image: a labelled column per kind of glyph, a row per glyph."""

from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_pil_image

CELL = 256  # width and height of a glyph in the grid, in pixels
HEADER = CELL // 4  # height of the row of labels
_LINE = 214  # grey of the lines between rows


def save_grid(
    columns: Sequence[torch.Tensor], labels: Sequence[str], path: Path
) -> None:
    """Save `columns`, each a batch of grey images in [-1, 1], side by side."""
    rows = len(columns[0])
    grid = Image.new("L", (len(columns) * CELL, HEADER + rows * CELL), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=HEADER * 7 // 16)
    for x, (label, column) in enumerate(zip(labels, columns, strict=True)):
        draw.text((x * CELL + CELL / 2, HEADER / 2), label, 0, font, anchor="mm")
        for y, glyph in enumerate((column.float().clamp(-1, 1) + 1) / 2):
            image = to_pil_image(glyph.cpu()).resize(
                (CELL, CELL), Image.Resampling.LANCZOS
            )
            grid.paste(image, (x * CELL, HEADER + y * CELL))
    for y in range(rows):
        top = HEADER + y * CELL
        draw.line((0, top, grid.width, top), fill=_LINE)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
