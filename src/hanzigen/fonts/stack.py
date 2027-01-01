"""Several font files used as one font, e.g. the three files of Jigmo."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from hanzigen.charsets import han_codepoints

FONT_SUFFIXES = {".ttf", ".otf", ".ttc"}


def find_font_files(path: Path) -> list[Path]:
    """`path` itself if it is a file, otherwise the font files inside it."""
    if path.is_file():
        return [path]
    files = sorted(p for p in path.glob("*") if p.suffix.lower() in FONT_SUFFIXES)
    if not files:
        raise FileNotFoundError(
            f"no font file (.ttf, .otf, .ttc) in {path}: put the font there, or change "
            "font.target or font.reference"
        )
    return files


def open_target(path: Path) -> FontStack:
    """The font to complete: one file, or all the volumes of one font.

    Of two weights only one would be learned, so they are refused.
    """
    fonts = FontStack(path)
    if variants := fonts.variants():
        raise ValueError(
            f"{path} holds variants of one font, such as {variants[0]} and "
            f"{variants[1]}: keep one weight there, with all its volumes"
        )
    return fonts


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
    """A glyph with visible ink."""

    glyph_set: Any
    name: str
    advance: int
    bounds: tuple[float, float, float, float]
    metrics: Metrics
    path: Path
    """The file it is in."""


@dataclass(frozen=True)
class _Face:
    cmap: dict[int, str]
    glyph_set: Any
    hmtx: Any
    metrics: Metrics
    path: Path

    @classmethod
    def open(cls, path: Path) -> _Face:
        font = TTFont(path, fontNumber=0)
        return cls(
            cmap=font.getBestCmap() or {},
            glyph_set=font.getGlyphSet(),
            hmtx=font["hmtx"],
            metrics=_read_metrics(font),
            path=path,
        )


class FontStack:
    """For each code point, the first file (by name) with a visible glyph wins."""

    def __init__(self, path: Path) -> None:
        self.paths = find_font_files(path)
        self._faces: list[_Face] = []
        self._pid: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Open files cannot be pickled to a DataLoader worker.
        return {"paths": self.paths, "_faces": [], "_pid": None}

    def _open_faces(self) -> list[_Face]:
        # A forked process must not share file handles with its parent.
        if self._pid != os.getpid():
            self._faces = [_Face.open(path) for path in self.paths]
            self._pid = os.getpid()
        return self._faces

    def variants(self) -> tuple[str, str] | None:
        """Two files that share most of their Chinese characters, if any.

        Such as two weights of a family: volumes of one font share next to none.
        """
        seen: list[tuple[str, set[int]]] = []
        for path, face in zip(self.paths, self._open_faces(), strict=True):
            han = face.cmap.keys() & han_codepoints()
            for other, theirs in seen:
                if len(han & theirs) * 2 > min(len(han), len(theirs)):
                    return other, path.name
            seen.append((path.name, han))
        return None

    def codepoints(self) -> set[int]:
        """Code points in any cmap. Some of their glyphs may be empty."""
        return set().union(*(face.cmap for face in self._open_faces()))

    def glyph(self, codepoint: int) -> Glyph | None:
        """None if the glyph is missing or empty."""
        for face in self._open_faces():
            name = face.cmap.get(codepoint)
            if name is None or name not in face.glyph_set:
                continue
            # BoundsPen follows components, so empty composites count as empty.
            pen = BoundsPen(face.glyph_set)
            face.glyph_set[name].draw(pen)
            if pen.bounds is None:
                continue
            x_min, y_min, x_max, y_max = pen.bounds
            if x_max <= x_min or y_max <= y_min:
                continue
            return Glyph(
                glyph_set=face.glyph_set,
                name=name,
                advance=face.hmtx[name][0],
                bounds=pen.bounds,
                metrics=face.metrics,
                path=face.path,
            )
        return None


def _read_metrics(font: TTFont) -> Metrics:
    # fontTools creates table attributes at run time, hence `Any`.
    head: Any = font["head"]
    # OS/2 typographic values describe the em box; `hhea` is far off in some
    # fonts, so it is only the fallback.
    if "OS/2" in font:
        os2: Any = font["OS/2"]
        return Metrics(head.unitsPerEm, os2.sTypoAscender, os2.sTypoDescender)
    hhea: Any = font["hhea"]
    return Metrics(head.unitsPerEm, hhea.ascent, hhea.descent)
