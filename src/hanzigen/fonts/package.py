"""Add the traced glyphs to a copy of the target font.

The target font is never changed, and neither are its glyphs: only characters it
cannot draw are added. If they do not all fit in one file (a font holds at most
65,535 glyphs), the first file is the target font filled up with characters of
the Basic Multilingual Plane, and the rest go into further fonts, one plane each.
"""

import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from fontTools.misc.transform import Transform
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.subset import Options, Subsetter
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable

from hanzigen.charsets import han_codepoints, load_charset
from hanzigen.config import Config
from hanzigen.files import remove_unfinished, written_whole
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.paths import RunPaths
from hanzigen.training.record import check_glyphs, check_model

MAX_GLYPHS = 65535  # the most glyphs a TrueType font can hold
FAMILY_SUFFIX = "HanziGen"  # after the family name of the target font
# Tables with one entry per glyph that are only speed hints, and the signature.
_DROPPED = ("DSIG", "hdmx", "LTSH", "VDMX")


@dataclass(frozen=True)
class Metrics:
    """Shared by every added glyph, read from the Han glyphs of the target."""

    advance: int
    vertical_advance: int | None
    vertical_origin: int | None


def packageable_font(fonts: FontStack) -> Path:
    """The one font file `package` can add glyphs to. Raises if there is none."""
    if len(fonts.paths) != 1:
        raise ValueError(f"package needs one font file, got {len(fonts.paths)}")
    path = fonts.paths[0]
    with TTFont(path, fontNumber=0) as font:
        if "glyf" not in font or "fvar" in font:
            raise ValueError(f"package only supports static TrueType fonts: {path}")
    return path


def package(config: Config) -> None:
    check_model(config)
    paths = RunPaths(config.name)
    traced = {
        int(svg.stem.removeprefix("U+"), base=16): svg
        for svg in sorted(paths.svg_dir.glob("U+*.svg"))
    }
    # The folder may hold glyphs of an earlier charset, which are not wanted.
    charset = set(load_charset(*config.generate.charset))
    outlines = {c: svg for c, svg in traced.items() if c in charset}
    if not outlines:
        raise FileNotFoundError(
            f"no outlines of the charset in {paths.svg_dir}. Run generate and "
            "vectorize first."
        )
    check_glyphs(paths)
    if len(traced) > len(outlines):
        print(f"{len(traced) - len(outlines):,} outlines left out: not in the charset")
    fonts = FontStack(config.font.target)
    base = packageable_font(fonts)
    with TTFont(base) as font:
        glyph_count = font["maxp"].numGlyphs
        metrics = _read_metrics(font)

    new = [c for c in outlines if fonts.glyph(c) is None]
    renderer = GlyphRenderer(fonts, config.data.img_size, config.data.padding)
    to_font = _pixels_to_font(renderer, fonts, metrics.advance)

    volumes = _split(sorted(new), MAX_GLYPHS - glyph_count, MAX_GLYPHS - 1)
    output = paths.fonts_dir
    output.mkdir(parents=True, exist_ok=True)
    remove_unfinished(output)
    written, empty = [], []
    for index, codepoints in enumerate(volumes, start=1):
        number = "" if index == 1 else f"-{index}"
        path = output / f"{base.stem}-{FAMILY_SUFFIX}{number}{base.suffix}"
        font = TTFont(base)
        if index > 1:
            _keep_only_notdef(font)
        empty += _add_glyphs(
            font,
            codepoints,
            outlines,
            to_font,
            metrics,
            config.package.curve_error_units,
        )
        _rename(font, config.package.family_name.strip(), index)
        with written_whole(path) as partial:
            font.save(partial)
        written.append(path)
        print(f"{path}: {len(codepoints):,} characters added")

    if len(outlines) > len(new):
        print(f"{len(outlines) - len(new):,} outlines skipped: the font has them")
    if empty:
        examples = "".join(chr(c) for c in empty[:10])
        print(f"Warning: {len(empty):,} glyphs have no outline ({examples})")
    stale = sorted(set(output.glob(f"{base.stem}-{FAMILY_SUFFIX}*")) - set(written))
    if stale:
        names = ", ".join(path.name for path in stale)
        print(f"Warning: from an earlier run, not updated: {names}")
    print("Check the license of the original font before sharing the new one.")


def _split(codepoints: list[int], room: int, later_room: int) -> list[list[int]]:
    """One volume if everything fits in the target font. Otherwise the target
    takes what it can of plane 0, then each plane gets fonts of its own."""
    if len(codepoints) <= room:
        return [codepoints]
    first = [c for c in codepoints if c <= 0xFFFF][: max(room, 0)]
    rest = codepoints[len(first) :] if first else codepoints
    volumes = [first]
    for plane in sorted({c >> 16 for c in rest}):
        members = [c for c in rest if c >> 16 == plane]
        volumes += [
            members[i : i + later_room] for i in range(0, len(members), later_room)
        ]
    return volumes


def _pixels_to_font(
    renderer: GlyphRenderer, fonts: FontStack, advance: int
) -> Transform:
    """Undo the rendering: SVG pixels (y down) to font units (y up), for a glyph
    of the given advance width."""
    any_glyph = next(
        glyph for c in sorted(fonts.codepoints()) if (glyph := fonts.glyph(c))
    )
    added = replace(any_glyph, advance=advance)
    flip = (1, 0, 0, -1, 0, renderer.img_size)
    return renderer.transform(added).inverse().transform(flip)


def _read_metrics(font: TTFont) -> Metrics:
    cmap = font.getBestCmap() or {}
    names = [cmap[c] for c in cmap.keys() & han_codepoints()]
    if not names:
        raise ValueError("the target font has no Han characters to take metrics from")
    advance = Counter(font["hmtx"][name][0] for name in names).most_common(1)[0][0]
    if "vmtx" not in font:
        return Metrics(advance, None, None)
    glyf, vmtx = font["glyf"], font["vmtx"]
    height = Counter(vmtx[name][0] for name in names).most_common(1)[0][0]
    origins = [
        vmtx[name][1] + glyf[name].yMax for name in names if glyf[name].numberOfContours
    ]
    return Metrics(advance, height, round(statistics.median(origins)))


def _trace(svg: Path, to_font: Transform) -> RecordingPen:
    """The contours of an SVG from `vectorize`, in font units, wound for TrueType."""
    pen = RecordingPen()
    root = ET.fromstring(svg.read_text(encoding="utf-8"))
    for element in root.iter("{http://www.w3.org/2000/svg}path"):
        matrix = to_font
        if transform := element.get("transform"):
            found = re.fullmatch(r"translate\(([^, ]+)[, ]+([^)]+)\)", transform)
            if not found:
                raise ValueError(f"{svg}: unsupported transform {transform!r}")
            matrix = to_font.translate(float(found[1]), float(found[2]))
        parse_path(element.get("d", ""), TransformPen(pen, matrix))
    # Outer contours run clockwise in TrueType: a negative area with y up.
    area = AreaPen()
    pen.replay(area)
    if area.value < 0:
        return pen
    reversed_pen = RecordingPen()
    pen.replay(ReverseContourPen(reversed_pen))
    return reversed_pen


def _add_glyphs(
    font: TTFont,
    codepoints: list[int],
    outlines: dict[int, Path],
    to_font: Transform,
    metrics: Metrics,
    curve_error: float,
) -> list[int]:
    """Append one glyph per code point. Returns those that came out empty."""
    for tag in _DROPPED:
        if tag in font:
            del font[tag]
    glyf, hmtx = font["glyf"], font["hmtx"]
    order = font.getGlyphOrder()
    taken = set(order)
    mapping, empty = {}, []
    for codepoint in codepoints:
        name = f"uni{codepoint:04X}" if codepoint <= 0xFFFF else f"u{codepoint:05X}"
        while name in taken:
            name += ".gen"
        pen = TTGlyphPen(None)
        _trace(outlines[codepoint], to_font).replay(Cu2QuPen(pen, curve_error))
        glyph = pen.glyph()
        glyph.recalcBounds(glyf)
        if not glyph.numberOfContours:
            empty.append(codepoint)
        glyf.glyphs[name] = glyph
        left = getattr(glyph, "xMin", 0)
        hmtx.metrics[name] = (metrics.advance, left)
        if "vmtx" in font and metrics.vertical_origin is not None:
            top = metrics.vertical_origin - getattr(glyph, "yMax", 0)
            font["vmtx"].metrics[name] = (metrics.vertical_advance, top)
        order.append(name)
        taken.add(name)
        mapping[codepoint] = name
    font.setGlyphOrder(order)
    glyf.glyphOrder = order
    _add_to_cmap(font, mapping)
    font["OS/2"].recalcUnicodeRanges(font)
    return empty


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


def _keep_only_notdef(font: TTFont) -> None:
    """An empty font with the metrics and names of the target."""
    options = Options(notdef_outline=True, name_IDs=["*"], name_languages=["*"])
    subsetter = Subsetter(options)
    subsetter.populate(unicodes=[])
    subsetter.subset(font)


def _rename(font: TTFont, family: str, volume: int) -> None:
    """A family name of its own, so it installs beside the original. Each further
    volume is a family too. `family` replaces the original name if given."""
    names = font["name"]
    number = "" if volume == 1 else f" {volume}"
    label = f"{FAMILY_SUFFIX}{number}"
    full = f"{family}{number}"
    # PostScript names are printable ASCII without spaces or brackets.
    postscript = re.sub(r"[^A-Za-z0-9-]", "", full) or f"{FAMILY_SUFFIX}{volume}"
    for record in list(names.names):
        if record.nameID not in (1, 3, 4, 6, 16, 18, 21):
            continue
        if family:
            text = postscript if record.nameID == 6 else full
        elif record.nameID == 6:
            text = f"{record.toUnicode()}-{label.replace(' ', '')}"
        else:
            text = f"{record.toUnicode()} {label}"
        key = (record.nameID, record.platformID, record.platEncID, record.langID)
        # Old Macintosh records cannot hold most names, so they are dropped.
        if record.platformID == 1 and not text.isascii():
            names.removeNames(*key)
        else:
            names.setName(text, *key)
