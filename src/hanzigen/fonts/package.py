"""Add the traced glyphs to a copy of the target font.

Every outline in `vectorize/` is used, whichever charset it was drawn for. The
target font is never changed. In the copy, characters it cannot draw are added;
those it has keep their glyphs, unless `package.replace_existing` is set. The new
font keeps the format of the target: a .ttf gets TrueType outlines and an .otf
CFF ones.

A replaced glyph keeps its widths, and its original stays if the outline is
empty. A glyph only one character uses is drawn over, which takes no room; a
shared one is left to the others, and the character gets a new glyph.

A target of several volumes stays one of as many, each copied; a new character
joins the volume that has most Chinese characters of its plane. What does not
fit (a font holds at most 65,535 glyphs) goes into further fonts, one plane
each. The new font is called `package.family_name`, and so are its files.
"""

import re
import shutil
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from typing import Any

from fontTools.misc.transform import Transform
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.boundsPen import ControlBoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.subset import Options, Subsetter
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable

from hanzigen.charsets import han_codepoints
from hanzigen.config import Config
from hanzigen.files import remove_unfinished, written_whole
from hanzigen.fonts.license import check_family_name, license_files
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack, open_target
from hanzigen.paths import RunPaths
from hanzigen.records import check_glyphs, check_model
from hanzigen.terminal import done, hint, say, warn

MAX_GLYPHS = 65535  # the most glyphs a font can hold
# Tables with one entry per glyph that are only speed hints, and the signature.
_DROPPED = ("DSIG", "hdmx", "LTSH", "VDMX")


@dataclass(frozen=True)
class Metrics:
    """Shared by every added glyph, read from the Han glyphs of the target."""

    advance: int
    vertical_advance: int | None
    vertical_origin: int | None


def packageable_fonts(fonts: FontStack) -> list[Path]:
    """The files of `fonts` if `package` can add glyphs to them. Raises if not."""
    for path in fonts.paths:
        with TTFont(path, fontNumber=0) as font:
            outlines = "glyf" in font or "CFF " in font
            if path.suffix.lower() == ".ttc" or "fvar" in font or not outlines:
                raise ValueError(f"package needs static .ttf or .otf fonts: {path}")
    return fonts.paths


class _Outcome:
    """What became of the outlines that could not all be used."""

    def __init__(self) -> None:
        self.empty: list[int] = []
        """Added, but with nothing in them."""
        self.kept: list[int] = []
        """Not replaced: the outline is empty."""


@dataclass
class _Volume:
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


def _survey(path: Path) -> _Volume:
    with TTFont(path, fontNumber=0) as font:
        mapped = frozenset(font.getBestCmap() or {})
        room = MAX_GLYPHS - font["maxp"].numGlyphs
    han = Counter(c >> 16 for c in mapped & han_codepoints())
    return _Volume(path, room, han, mapped)


def package(config: Config) -> None:
    check_model(config)
    paths = RunPaths(config.name)
    outlines = _current_outlines(paths)
    fonts = open_target(config.font.target)
    sources = packageable_fonts(fonts)
    family = config.package.family_name
    for source in sources:
        check_family_name(source, family)

    found = {c: fonts.glyph(c) for c in outlines}
    new = [c for c, glyph in found.items() if glyph is None]
    present = {c: glyph.path for c, glyph in found.items() if glyph is not None}
    # The file with the most characters of the Basic Multilingual Plane comes
    # first: it gets the plain name, and is the model for any further one.
    targets = sorted(map(_survey, sources), key=lambda v: -v.han[0])
    primary = targets[0].source
    with TTFont(primary) as font:
        if _read_metrics(font) is None:
            raise ValueError("the target font has no Han characters")
    full: list[int] = []
    if config.package.replace_existing:
        for volume in targets:
            own = sorted(c for c, path in present.items() if path == volume.source)
            full += _plan_replacements(volume, own)
    volumes = _distribute(sorted(new), targets, MAX_GLYPHS - 1)

    output = paths.package_dir
    output.mkdir(parents=True, exist_ok=True)
    remove_unfinished(output)
    written, outcome = [], _Outcome()
    for index, volume in enumerate(volumes, start=1):
        font = TTFont(volume.source)
        suffix = ".otf" if "CFF " in font else ".ttf"
        if volume.emptied:
            _keep_only_notdef(font)
        if volume.added or volume.replaced:
            _fill(font, volume, primary, outlines, config, outcome)
        _rename(font, family, index)
        number = "" if index == 1 else f"-{index}"
        path = output / f"{family}{number}{suffix}"
        with written_whole(path) as unfinished:
            font.save(unfinished)
        written.append(path)
        detail = f"{len(volume.added):,} characters added"
        if config.package.replace_existing:
            replaced = set(volume.replaced) - set(outcome.kept)
            detail += f", {len(replaced):,} replaced"
        done("package", path, detail)
    for license_file in license_files(primary):
        with written_whole(output / license_file.name) as unfinished:
            shutil.copyfile(license_file, unfinished)

    if present and not config.package.replace_existing:
        say(
            "package",
            f"{len(present):,} outlines skipped: the font has these characters "
            "(package.replace_existing replaces them)",
        )
    for codepoints, what in (
        (outcome.empty, "glyphs have no outline"),
        (outcome.kept, "glyphs kept as they were: their outline is empty"),
        (full, "glyphs kept as they were: no room for a glyph of their own"),
    ):
        if codepoints:
            examples = "".join(chr(c) for c in codepoints[:10])
            warn("package", f"{len(codepoints):,} {what} ({examples})")
    _warn_of_stale(output, written, family)
    hint("package", "check the license of the original font before sharing the new one")


def _plan_replacements(volume: _Volume, codepoints: list[int]) -> list[int]:
    """Give `volume` the characters of its own to replace, and set room aside for
    those that need a new glyph. Returns those there is no room for."""
    with TTFont(volume.source) as font:
        shared = _shared(font, codepoints)
    fits = set(sorted(shared)[: max(volume.room, 0)])
    volume.room -= len(fits)
    volume.replaced = [c for c in codepoints if c not in shared or c in fits]
    return sorted(shared - fits)


def _shared(font: TTFont, codepoints: list[int]) -> set[int]:
    """The characters whose glyph something else uses too, so that drawing over
    it would change more than the character."""
    cmap = font.getBestCmap() or {}
    users = Counter(cmap.values())
    parts = {".notdef"}
    if "glyf" in font:
        glyf: Any = font["glyf"]
        for name in font.getGlyphOrder():
            if glyf[name].isComposite():
                parts.update(glyf[name].getComponentNames(glyf))
    return {c for c in codepoints if users[cmap[c]] > 1 or cmap[c] in parts}


def _fill(
    font: TTFont,
    volume: _Volume,
    primary: Path,
    outlines: dict[int, Path],
    config: Config,
    outcome: _Outcome,
) -> None:
    """Add and replace the glyphs of `volume` in its copy."""
    # A file without Chinese characters has no size of its own for them.
    shape = volume.source if volume.han or volume.emptied else primary
    with TTFont(shape) as measured:
        metrics = _read_metrics(measured)
    assert metrics
    stack = FontStack(shape)
    renderer = GlyphRenderer(stack, config.data.image_size, config.data.padding)
    _write_glyphs(
        font,
        volume,
        outlines,
        cache(partial(_pixels_to_font, renderer, stack)),
        metrics,
        config.package.curve_error_units,
        outcome,
    )


def _warn_of_stale(output: Path, written: list[Path], family: str) -> None:
    """Say which volumes an earlier run left that this one did not write."""
    volume_name = re.compile(rf"{re.escape(family)}(-\d+)?\.(ttf|otf)")
    stale = sorted(
        p for p in set(output.iterdir()) - set(written) if volume_name.fullmatch(p.name)
    )
    if stale:
        names = ", ".join(path.name for path in stale)
        warn("package", f"from an earlier run, not updated: {names}")


def _current_outlines(paths: RunPaths) -> dict[int, Path]:
    """Every outline by its code point. Raises if one of them is not what its
    glyph image would be traced to now."""
    svgs = {svg.stem: svg for svg in sorted(paths.vectorize_dir.glob("U+*.svg"))}
    if not svgs:
        raise FileNotFoundError(
            f"no outlines in {paths.vectorize_dir}. Run generate and vectorize first."
        )
    check_glyphs(paths)
    # `vectorize` removes it while it traces everything again.
    if not paths.vectorization_record.is_file():
        raise ValueError("vectorize did not finish. Run vectorize again.")
    pngs = {png.stem: png for png in paths.generate_dir.glob("U+*.png")}
    untraced = [
        stem
        for stem, png in pngs.items()
        if stem not in svgs or svgs[stem].stat().st_mtime_ns < png.stat().st_mtime_ns
    ]
    if untraced:
        raise ValueError(
            f"{len(untraced):,} glyphs were drawn after the last tracing. Run "
            "vectorize first."
        )
    if alone := svgs.keys() - pngs.keys():
        warn(
            "package",
            f"{len(alone):,} outlines have no glyph image and are added as "
            "they are. Delete their SVGs to leave them out.",
        )
    return {int(stem.removeprefix("U+"), base=16): svg for stem, svg in svgs.items()}


def _distribute(
    codepoints: list[int], targets: list[_Volume], later_room: int
) -> list[_Volume]:
    """The files of the new font, each with the new characters it gets: those of
    the target, then further copies of the first for what does not fit."""
    wanted: list[list[int]] = [[] for _ in targets]
    for codepoint in codepoints:
        wanted[_home(codepoint, targets)].append(codepoint)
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
                _Volume(source, 0, Counter(), frozenset(), added, emptied=True)
            )
    return targets + further


def _home(codepoint: int, volumes: list[_Volume]) -> int:
    """The file of the target a new character belongs to."""
    for index, volume in enumerate(volumes):
        # It is there without ink: the new glyph takes its place.
        if codepoint in volume.mapped:
            return index
    plane = codepoint >> 16
    # The first of equals, so the first file if none has the plane.
    return max(range(len(volumes)), key=lambda index: volumes[index].han[plane])


def _pixels_to_font(
    renderer: GlyphRenderer, fonts: FontStack, advance: int
) -> Transform:
    """Undo the rendering: SVG pixels (y down) to font units (y up), for a glyph
    of the given advance width."""
    any_glyph = next(
        glyph for c in sorted(fonts.codepoints()) if (glyph := fonts.glyph(c))
    )
    added = replace(any_glyph, advance=advance)
    flip = (1, 0, 0, -1, 0, renderer.image_size)
    return renderer.transform(added).inverse().transform(flip)


def _read_metrics(font: TTFont) -> Metrics | None:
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
        vmtx[name][1] + bounds[3] for name in names if (bounds := _bounds(glyphs, name))
    ]
    return Metrics(advance, height, round(statistics.median(origins)))


def _bounds(glyphs: Any, name: str) -> tuple[float, float, float, float] | None:
    """The box around the points of a glyph, or None if it has none."""
    pen = ControlBoundsPen(glyphs)
    glyphs[name].draw(pen)
    return pen.bounds


def _trace(svg: Path, to_font: Transform, clockwise: bool) -> RecordingPen:
    """The contours of an SVG from `vectorize`, in font units. Outer contours run
    `clockwise` as in TrueType, or the other way as in CFF."""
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
    # With y up, a negative area is a clockwise contour.
    area = AreaPen()
    pen.replay(area)
    if (area.value < 0) == clockwise:
        return pen
    reversed_pen = RecordingPen()
    pen.replay(ReverseContourPen(reversed_pen))
    return reversed_pen


def _metrics_of(font: TTFont, name: str, common: Metrics) -> Metrics:
    """The widths of a glyph of the font, which a replacement keeps."""
    advance = font["hmtx"][name][0]
    if "vmtx" not in font:
        return Metrics(advance, None, None)
    height, top = font["vmtx"][name]
    if "VORG" in font:
        vorg = font["VORG"]
        origin = vorg.VOriginRecords.get(name, vorg.defaultVertOriginY)
    elif bounds := _bounds(font.getGlyphSet(), name):
        origin = round(top + bounds[3])
    else:
        origin = common.vertical_origin
    return Metrics(advance, height, origin)


def _write_glyphs(
    font: TTFont,
    volume: _Volume,
    outlines: dict[int, Path],
    to_font: Callable[[int], Transform],
    common: Metrics,
    curve_error: float,
    outcome: _Outcome,
) -> None:
    """One glyph per code point: drawn over the one it has, or appended."""
    for tag in _DROPPED:
        if tag in font:
            del font[tag]
    writer = _CffWriter(font) if "CFF " in font else _TrueTypeWriter(font, curve_error)
    order = list(font.getGlyphOrder())
    taken = set(order)
    cmap = dict(font.getBestCmap() or {})
    shared = _shared(font, volume.replaced)
    # Read before any glyph changes.
    old = {c: _metrics_of(font, cmap[c], common) for c in volume.replaced}
    mapping = {}
    for codepoint in [*volume.replaced, *volume.added]:
        replacing = codepoint in old
        metrics = old[codepoint] if replacing else common
        contours = _trace(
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
    """Adds glyphs to a `CFF ` table, keeping the cubic curves as traced. In a
    CID-keyed font, such as the CJK fonts of Noto, glyphs are numbered and each
    belongs to a font dictionary: they join the one most Han glyphs are in."""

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


def _keep_only_notdef(font: TTFont) -> None:
    """An empty font with the metrics and names of the target."""
    options = Options(notdef_outline=True, name_IDs=["*"], name_languages=["*"])
    subsetter = Subsetter(options)
    subsetter.populate(unicodes=[])
    subsetter.subset(font)


def _rename(font: TTFont, family: str, volume: int) -> None:
    """Call the font `family`, with its style as before, so it installs beside the
    original. Each further volume is a family too."""
    names = font["name"]
    if volume > 1:
        family = f"{family} {volume}"
    style = names.getDebugName(17) or names.getDebugName(2) or "Regular"
    # A font with many weights keeps the weight in its legacy family name (ID 1),
    # after the family name proper (ID 16).
    legacy, preferred = names.getDebugName(1) or "", names.getDebugName(16)
    weight = ""
    if preferred and legacy.startswith(preferred):
        weight = legacy[len(preferred) :]
    full = family if style == "Regular" else f"{family} {style}"
    # PostScript names are at most 63 characters of printable ASCII, without
    # spaces or brackets.
    plain = [re.sub(r"[^A-Za-z0-9-]", "", part) for part in (family, style)]
    postscript = f"{plain[0] or f'HanziGen{volume}'}-{plain[1] or 'Regular'}"[:63]
    texts = {
        1: family + weight,
        3: postscript,
        4: full,
        6: postscript,
        16: family,
        18: full,
        21: family,
    }
    for record in list(names.names):
        if record.nameID not in texts:
            continue
        text = texts[record.nameID]
        key = (record.nameID, record.platformID, record.platEncID, record.langID)
        # Old Macintosh records cannot hold most names, so they are dropped.
        if record.platformID == 1 and not text.isascii():
            names.removeNames(*key)
        else:
            names.setName(text, *key)
    if "CFF " in font:
        # CFF has names of its own, in ASCII only.
        cff: Any = font["CFF "].cff
        top = cff[cff.fontNames[0]]
        top.FamilyName = family if family.isascii() else postscript
        top.FullName = full if full.isascii() else postscript
        cff.fontNames[0] = postscript
