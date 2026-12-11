"""One or more font files used as a single font.

Large fonts such as Jigmo are split into several files. For each code point the
first file (sorted by name) that has a visible glyph wins.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

FONT_SUFFIXES = {".ttf", ".otf", ".ttc"}

Bounds = tuple[float, float, float, float]


def find_font_files(path: Path) -> list[Path]:
    """`path` itself if it is a file, otherwise the font files inside it."""
    if path.is_file():
        return [path]
    files = sorted(p for p in path.glob("*") if p.suffix.lower() in FONT_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"no font file (.ttf, .otf, .ttc) found in {path}")
    return files


@dataclass(frozen=True)
class Metrics:
    """Font-wide measurements, in font units."""

    units_per_em: int
    ascender: int
    descender: int

    @property
    def vertical_center(self) -> float:
        return (self.ascender + self.descender) / 2


@dataclass(frozen=True)
class Glyph:
    """A visible glyph and where it comes from."""

    glyph_set: Any
    name: str
    advance: int
    bounds: Bounds
    metrics: Metrics


class FontStack:
    def __init__(self, path: Path) -> None:
        self.paths = find_font_files(path)
        self._fonts: list[TTFont] = []
        self._pid: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Open fonts cannot be sent to a DataLoader worker; it reopens them.
        return {"paths": self.paths, "_fonts": [], "_pid": None}

    def _load(self) -> list[TTFont]:
        # A forked worker must not share file handles with its parent, so every
        # process opens the fonts once for itself.
        if self._pid != os.getpid():
            self._fonts = [TTFont(path, fontNumber=0) for path in self.paths]
            self._glyph_sets = [font.getGlyphSet() for font in self._fonts]
            self._cmaps = [font.getBestCmap() or {} for font in self._fonts]
            self._metrics = [_read_metrics(font) for font in self._fonts]
            self._pid = os.getpid()
        return self._fonts

    def codepoints(self) -> set[int]:
        """Code points listed in any cmap. Some of their glyphs may be empty."""
        self._load()
        return set().union(*self._cmaps)

    def glyph(self, codepoint: int) -> Glyph | None:
        """The glyph for a code point, or None if it is missing or empty."""
        fonts = self._load()
        for index, font in enumerate(fonts):
            name = self._cmaps[index].get(codepoint)
            glyph_set = self._glyph_sets[index]
            if name is None or name not in glyph_set:
                continue
            # BoundsPen follows components, so a composite of empty glyphs counts
            # as empty.
            pen = BoundsPen(glyph_set)
            glyph_set[name].draw(pen)
            if pen.bounds is None:
                continue
            x_min, y_min, x_max, y_max = pen.bounds
            if x_max <= x_min or y_max <= y_min:
                continue
            return Glyph(
                glyph_set=glyph_set,
                name=name,
                advance=font["hmtx"][name][0],
                bounds=pen.bounds,
                metrics=self._metrics[index],
            )
        return None


def _read_metrics(font: TTFont) -> Metrics:
    # fontTools fills in table attributes at run time, so they cannot be typed.
    head: Any = font["head"]
    # The OS/2 typographic values describe the em box. `hhea` is far off in some
    # fonts, so it is only used when there is no OS/2 table.
    if "OS/2" in font:
        os2: Any = font["OS/2"]
        return Metrics(head.unitsPerEm, os2.sTypoAscender, os2.sTypoDescender)
    hhea: Any = font["hhea"]
    return Metrics(head.unitsPerEm, hhea.ascent, hhea.descent)
