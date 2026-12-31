"""Put glyphs into a `glyf` or `CFF ` table, with their widths and code points."""

import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fontTools.misc.transform import Transform
from fontTools.pens.boundsPen import ControlBoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable

from hanzigen.charsets import han_codepoints
from hanzigen.package.outlines import read_outline
from hanzigen.package.volumes import Volume, shared_glyphs

# Tables with one entry per glyph that are only speed hints, and the signature.
_DROPPED = ("DSIG", "hdmx", "LTSH", "VDMX")


@dataclass(frozen=True)
class Metrics:
    """Shared by every added glyph, read from the Han glyphs of the target."""

    advance: int
    vertical_advance: int | None
    vertical_origin: int | None


class Outcome:
    """What became of the outlines that could not all be used."""

    def __init__(self) -> None:
        self.empty: list[int] = []
        """Added, but with nothing in them."""
        self.kept: list[int] = []
        """Not replaced: the outline is empty."""


def read_metrics(font: TTFont) -> Metrics | None:
    """None for a font without Han characters."""
    cmap = font.getBestCmap() or {}
    names = [cmap[c] for c in cmap.keys() & han_codepoints()]
    if not names:
        return None
    advance = Counter(font["hmtx"][name][0] for name in names).most_common(1)[0][0]
    if "vmtx" not in font:
        return Metrics(advance, None, None)
    vmtx, glyphs = font["vmtx"], font.getGlyphSet()
    height = Counter(vmtx[name][0] for name in names).most_common(1)[0][0]
    origins = [
        vmtx[name][1] + bounds[3]
        for name in names
        if (bounds := glyph_bounds(glyphs, name))
    ]
    return Metrics(advance, height, round(statistics.median(origins)))


def glyph_bounds(glyphs: Any, name: str) -> tuple[float, float, float, float] | None:
    """The box around the points of a glyph, or None if it has none."""
    pen = ControlBoundsPen(glyphs)
    glyphs[name].draw(pen)
    return pen.bounds


def keep_only_notdef(font: TTFont) -> None:
    """An empty font with the metrics and names of the target."""
    options = Options(notdef_outline=True, name_IDs=["*"], name_languages=["*"])
    subsetter = Subsetter(options)
    subsetter.populate(unicodes=[])
    subsetter.subset(font)


def write_glyphs(
    font: TTFont,
    volume: Volume,
    outlines: dict[int, Path],
    to_font: Callable[[int], Transform],
    common: Metrics,
    curve_error: float,
    outcome: Outcome,
) -> None:
    """One glyph per code point: drawn over the one it has, or appended."""
    for tag in _DROPPED:
        if tag in font:
            del font[tag]
    writer = _CffWriter(font) if "CFF " in font else _TrueTypeWriter(font, curve_error)
    order = list(font.getGlyphOrder())
    taken = set(order)
    cmap = dict(font.getBestCmap() or {})
    shared = shared_glyphs(font, volume.replaced)
    # Read before any glyph changes.
    old = {c: metrics_of(font, cmap[c], common) for c in volume.replaced}
    mapping = {}
    for codepoint in [*volume.replaced, *volume.added]:
        replacing = codepoint in old
        metrics = old[codepoint] if replacing else common
        contours = read_outline(
            outlines[codepoint], to_font(metrics.advance), writer.clockwise
        )
        area = ControlBoundsPen(None)
        contours.replay(area)
        if replacing and area.bounds is None:
            outcome.kept.append(codepoint)
            continue
        if replacing and codepoint not in shared:
            name = cmap[codepoint]
        else:
            name = writer.name(codepoint, taken)
            order.append(name)
            taken.add(name)
            mapping[codepoint] = name
        bounds = writer.add(name, contours, metrics.advance)
        if bounds is None:
            outcome.empty.append(codepoint)
        _set_metrics(font, name, metrics, bounds)
    font.setGlyphOrder(order)
    writer.finish(order)
    _add_to_cmap(font, mapping)
    font["OS/2"].recalcUnicodeRanges(font)


def metrics_of(font: TTFont, name: str, common: Metrics) -> Metrics:
    """The widths of a glyph of the font, which a replacement keeps."""
    advance = font["hmtx"][name][0]
    if "vmtx" not in font:
        return Metrics(advance, None, None)
    height, top = font["vmtx"][name]
    if "VORG" in font:
        vorg = font["VORG"]
        origin = vorg.VOriginRecords.get(name, vorg.defaultVertOriginY)
    elif bounds := glyph_bounds(font.getGlyphSet(), name):
        origin = round(top + bounds[3])
    else:
        origin = common.vertical_origin
    return Metrics(advance, height, origin)


def _set_metrics(
    font: TTFont,
    name: str,
    metrics: Metrics,
    bounds: tuple[float, float, float, float] | None,
) -> None:
    x_min, y_max = (bounds[0], bounds[3]) if bounds else (0, 0)
    font["hmtx"].metrics[name] = (metrics.advance, round(x_min))
    if "vmtx" in font and metrics.vertical_origin is not None:
        top = metrics.vertical_origin - round(y_max)
        font["vmtx"].metrics[name] = (metrics.vertical_advance, top)
        if "VORG" in font:
            vorg = font["VORG"]
            if metrics.vertical_origin != vorg.defaultVertOriginY:
                vorg.VOriginRecords[name] = metrics.vertical_origin


def _free_name(codepoint: int, taken: set[str]) -> str:
    name = f"uni{codepoint:04X}" if codepoint <= 0xFFFF else f"u{codepoint:05X}"
    while name in taken:
        name += ".gen"
    return name


class _TrueTypeWriter:
    """Adds glyphs to a `glyf` table, as quadratic curves."""

    clockwise = True

    def __init__(self, font: TTFont, curve_error: float) -> None:
        self.glyf: Any = font["glyf"]
        self.curve_error = curve_error

    def name(self, codepoint: int, taken: set[str]) -> str:
        return _free_name(codepoint, taken)

    def add(
        self, name: str, contours: RecordingPen, advance: int
    ) -> tuple[float, float, float, float] | None:
        pen = TTGlyphPen(None)
        contours.replay(Cu2QuPen(pen, self.curve_error))
        glyph = pen.glyph()
        glyph.recalcBounds(self.glyf)
        self.glyf.glyphs[name] = glyph
        if not glyph.numberOfContours:
            return None
        return glyph.xMin, glyph.yMin, glyph.xMax, glyph.yMax

    def finish(self, order: list[str]) -> None:
        self.glyf.glyphOrder = order


class _CffWriter:
    """Adds glyphs to a `CFF ` table, keeping the cubic curves.

    In a CID-keyed font, such as the CJK fonts of Noto, glyphs are numbered and
    each belongs to a font dictionary: they join the one most Han glyphs are in.
    """

    clockwise = False

    def __init__(self, font: TTFont) -> None:
        self.font = font
        cff: Any = font["CFF "].cff
        self.top = cff[cff.fontNames[0]]
        self.global_subrs = cff.GlobalSubrs
        self.cid = hasattr(self.top, "ROS")
        if self.cid:
            self._join_han_dictionary(font)

    def _join_han_dictionary(self, font: TTFont) -> None:
        cmap = font.getBestCmap() or {}
        used = Counter(
            self.top.FDSelect[font.getGlyphID(cmap[c])]
            for c in cmap.keys() & han_codepoints()
        )
        # A further volume starts with `.notdef` alone.
        self.dictionary = used.most_common(1)[0][0] if used else self.top.FDSelect[0]
        self.next_cid = 1

    def name(self, codepoint: int, taken: set[str]) -> str:
        if not self.cid:
            return _free_name(codepoint, taken)
        # A subset keeps the numbers of the full font, so fill the gaps.
        while f"cid{self.next_cid:05d}" in taken:
            self.next_cid += 1
        return f"cid{self.next_cid:05d}"

    def add(
        self, name: str, contours: RecordingPen, advance: int
    ) -> tuple[float, float, float, float] | None:
        strings = self.top.CharStrings
        there = name in strings.charStrings
        if not self.cid:
            private = self.top.Private
        else:
            # A glyph that is there stays with its dictionary.
            index = (
                self.top.FDSelect[self.font.getGlyphID(name)]
                if there
                else self.dictionary
            )
            private = self.top.FDArray[index].Private
        # A charstring leaves out the default width, and writes others relative
        # to the nominal one.
        default = getattr(private, "defaultWidthX", 0)
        nominal = getattr(private, "nominalWidthX", 0)
        pen = T2CharStringPen(None if advance == default else advance - nominal, None)
        contours.replay(pen)
        charstring = pen.getCharString(private, self.global_subrs)
        if there:
            strings[name] = charstring
        elif strings.charStringsAreIndexed:
            strings.charStringsIndex.append(charstring)
            strings.charStrings[name] = len(strings.charStringsIndex) - 1
        else:
            strings.charStrings[name] = charstring
        if self.cid and not there:
            self.top.FDSelect.append(self.dictionary)
        bounds = ControlBoundsPen(None)
        contours.replay(bounds)
        return bounds.bounds

    def finish(self, order: list[str]) -> None:
        self.top.charset = order
        if self.cid:
            highest = max(int(name[3:]) for name in order if name.startswith("cid"))
            self.top.CIDCount = max(self.top.CIDCount, highest + 1)


def _add_to_cmap(font: TTFont, mapping: dict[int, str]) -> None:
    cmap = font["cmap"]
    # An emptied font has lost its tables, so the ones needed are made again.
    needed = [(4, 1)]
    if any(codepoint > 0xFFFF for codepoint in mapping):
        needed.append((12, 10))
    for number, encoding in needed:
        if not any(t.format == number and t.isUnicode() for t in cmap.tables):
            table = CmapSubtable.newSubtable(number)
            table.platformID, table.platEncID, table.language = 3, encoding, 0
            table.cmap = {
                c: n
                for c, n in (font.getBestCmap() or {}).items()
                if number == 12 or c <= 0xFFFF
            }
            cmap.tables.append(table)
    for table in cmap.tables:
        if table.isUnicode():
            limit = 0x10FFFF if table.format in (12, 13) else 0xFFFF
            table.cmap.update({c: n for c, n in mapping.items() if c <= limit})
