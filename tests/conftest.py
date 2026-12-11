"""Tiny fonts built on the fly, so no font file has to live in the repository."""

from collections.abc import Callable
from pathlib import Path

import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

UNITS_PER_EM = 1000
ASCENDER = 880
DESCENDER = -120

Box = tuple[int, int, int, int]
MakeFont = Callable[..., Path]


def box_glyph(box: Box | None):
    """A rectangle (x_min, y_min, x_max, y_max), or an empty glyph."""
    pen = TTGlyphPen(None)
    if box is not None:
        x_min, y_min, x_max, y_max = box
        pen.moveTo((x_min, y_min))
        pen.lineTo((x_min, y_max))
        pen.lineTo((x_max, y_max))
        pen.lineTo((x_max, y_min))
        pen.closePath()
    return pen.glyph()


@pytest.fixture
def make_font(tmp_path: Path) -> MakeFont:
    """Build a TTF mapping each code point to a rectangle (or None for empty)."""

    def make(glyphs: dict[int, Box | None], name: str = "test") -> Path:
        names = {codepoint: f"uni{codepoint:04X}" for codepoint in glyphs}
        order = [".notdef", *names.values()]

        builder = FontBuilder(UNITS_PER_EM, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(names)
        outlines = {names[c]: box_glyph(box) for c, box in glyphs.items()}
        builder.setupGlyf({".notdef": box_glyph(None), **outlines})
        glyf = builder.font["glyf"]
        builder.setupHorizontalMetrics(
            {n: (UNITS_PER_EM, getattr(glyf[n], "xMin", 0)) for n in order}
        )
        builder.setupHorizontalHeader(ascent=ASCENDER, descent=DESCENDER)
        builder.setupNameTable({"familyName": name, "styleName": "Regular"})
        builder.setupOS2(sTypoAscender=ASCENDER, sTypoDescender=DESCENDER)
        builder.setupPost()

        path = tmp_path / f"{name}.ttf"
        builder.save(path)
        return path

    return make
