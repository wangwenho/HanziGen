"""Render glyphs relative to their em box.

All glyphs of a font share one scale and baseline, so their relative size and
position survive, and generated images can be mapped back to font units. The
canvas is the em box plus `padding` on each side.
"""

import math
from collections.abc import Iterable

import numpy as np
from fontTools.misc.transform import Transform
from fontTools.pens.freetypePen import FreeTypePen

from hanzigen.fonts.stack import FontStack, Glyph


class GlyphRenderer:
    """Draws glyphs of `fonts` on square canvases of `img_size` pixels. A glyph
    is centred horizontally on its advance width and vertically on
    `vertical_center` (the middle of the ascender and descender if None)."""

    def __init__(
        self,
        fonts: FontStack,
        img_size: int,
        padding: float,
        vertical_center: float | None = None,
    ) -> None:
        self.fonts = fonts
        self.img_size = img_size
        self.padding = padding
        self.vertical_center = vertical_center

    def center_of(self, glyph: Glyph) -> tuple[float, float]:
        """The point, in font units, that lands in the middle of the canvas."""
        y = self.vertical_center
        if y is None:
            y = glyph.metrics.vertical_center
        return glyph.advance / 2, y

    def transform(self, glyph: Glyph) -> Transform:
        """Font units to canvas pixels, both with the y axis pointing up."""
        scale = self.img_size / (glyph.metrics.units_per_em * (1 + 2 * self.padding))
        x, y = self.center_of(glyph)
        half = self.img_size / 2
        return Transform(scale, 0, 0, scale, half - x * scale, half - y * scale)

    def required_padding(self, glyph: Glyph) -> float:
        """The smallest padding at which this glyph is not clipped."""
        x, y = self.center_of(glyph)
        x_min, y_min, x_max, y_max = glyph.bounds
        reach = max(x - x_min, x_max - x, y - y_min, y_max - y)
        return max(0.0, reach / glyph.metrics.units_per_em - 0.5)

    def find_clipped(self, codepoints: Iterable[int]) -> tuple[list[int], float]:
        """Return the clipped code points, and the padding (rounded up to 0.01)
        that would fit all of them."""
        clipped, widest = [], 0.0
        for codepoint in codepoints:
            glyph = self.fonts.glyph(codepoint)
            if glyph is None:
                continue
            needed = self.required_padding(glyph)
            widest = max(widest, needed)
            if needed > self.padding:
                clipped.append(codepoint)
        return clipped, math.ceil(widest * 100) / 100

    def render(self, codepoint: int) -> np.ndarray | None:
        """Ink coverage in [0, 1], shape (img_size, img_size), top row first."""
        glyph = self.fonts.glyph(codepoint)
        if glyph is None:
            return None
        pen = FreeTypePen(glyph.glyph_set)
        glyph.glyph_set[glyph.name].draw(pen)
        image = pen.array(
            width=self.img_size,
            height=self.img_size,
            transform=self.transform(glyph),
        )
        return np.asarray(image, dtype=np.float32)
