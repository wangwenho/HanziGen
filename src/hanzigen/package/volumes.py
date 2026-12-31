"""Which file of the new font gets which character."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont

from hanzigen.charsets import han_codepoints
from hanzigen.fonts.stack import FontStack

MAX_GLYPHS = 65535  # the most glyphs a font can hold


def packageable_fonts(fonts: FontStack) -> list[Path]:
    """The files of `fonts` if `package` can add glyphs to them. Raises if not."""
    for path in fonts.paths:
        with TTFont(path, fontNumber=0) as font:
            outlines = "glyf" in font or "CFF " in font
            if path.suffix.lower() == ".ttc" or "fvar" in font or not outlines:
                raise ValueError(f"package needs static .ttf or .otf fonts: {path}")
    return fonts.paths


@dataclass
class Volume:
    """One file of the new font: a copy of a file of the target."""

    source: Path
    room: int
    """Glyphs it can still take."""
    han: Counter[int]
    """Its Chinese characters, counted by plane."""
    mapped: frozenset[int]
    added: list[int] = field(default_factory=list)
    replaced: list[int] = field(default_factory=list)
    """Characters it has, which get the glyph of their outline."""
    emptied: bool = False
    """Whether it starts with no glyph of its source."""

    @property
    def plane(self) -> int:
        """The plane most of its Chinese characters are in."""
        return max(self.han, key=self.han.__getitem__, default=0)


def survey(path: Path) -> Volume:
    with TTFont(path, fontNumber=0) as font:
        mapped = frozenset(font.getBestCmap() or {})
        room = MAX_GLYPHS - font["maxp"].numGlyphs
    han = Counter(c >> 16 for c in mapped & han_codepoints())
    return Volume(path, room, han, mapped)


def plan_replacements(volume: Volume, codepoints: list[int]) -> list[int]:
    """Give `volume` the characters of its own to replace.

    Sets room aside for those that need a new glyph, and returns those there is no
    room for.
    """
    with TTFont(volume.source) as font:
        shared = shared_glyphs(font, codepoints)
    fits = set(sorted(shared)[: max(volume.room, 0)])
    volume.room -= len(fits)
    volume.replaced = [c for c in codepoints if c not in shared or c in fits]
    return sorted(shared - fits)


def shared_glyphs(font: TTFont, codepoints: list[int]) -> set[int]:
    """The characters whose glyph something else uses too."""
    cmap = font.getBestCmap() or {}
    users = Counter(cmap.values())
    parts = {".notdef"}
    if "glyf" in font:
        glyf: Any = font["glyf"]
        for name in font.getGlyphOrder():
            if glyf[name].isComposite():
                parts.update(glyf[name].getComponentNames(glyf))
    return {c for c in codepoints if users[cmap[c]] > 1 or cmap[c] in parts}


def distribute(
    codepoints: list[int], targets: list[Volume], later_room: int
) -> list[Volume]:
    """The files of the new font, each with its new characters.

    Those of the target, then further copies of the first for what does not fit.
    """
    wanted: list[list[int]] = [[] for _ in targets]
    for codepoint in codepoints:
        wanted[home(codepoint, targets)].append(codepoint)
    rest: list[int] = []
    for volume, members in zip(targets, wanted, strict=True):
        volume.added = members
        if len(members) > volume.room:
            # A file that cannot take them all takes what it can of its plane.
            own = [c for c in members if c >> 16 == volume.plane]
            volume.added = own[: max(volume.room, 0)]
            taken = set(volume.added)
            rest += [c for c in members if c not in taken]
    further = []
    for plane in sorted({c >> 16 for c in rest}):
        members = sorted(c for c in rest if c >> 16 == plane)
        for start in range(0, len(members), later_room):
            added = members[start : start + later_room]
            source = targets[0].source
            further.append(
                Volume(source, 0, Counter(), frozenset(), added, emptied=True)
            )
    return targets + further


def home(codepoint: int, volumes: list[Volume]) -> int:
    """The file of the target a new character belongs to."""
    for index, volume in enumerate(volumes):
        # It is there without ink: the new glyph takes its place.
        if codepoint in volume.mapped:
            return index
    plane = codepoint >> 16
    # The first of equals, so the first file if none has the plane.
    return max(range(len(volumes)), key=lambda index: volumes[index].han[plane])
