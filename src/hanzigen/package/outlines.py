"""Read the outlines of `vectorize` in font units."""

import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

from fontTools.misc.transform import Transform
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.svgLib.path import parse_path

from hanzigen.errors import StepNeeded
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.paths import RunPaths
from hanzigen.records import check_glyphs
from hanzigen.terminal import plural, warn


def current_outlines(paths: RunPaths) -> dict[int, Path]:
    """Every outline by its code point.

    Raises if one is not what its glyph image would be traced to now.
    """
    svgs = {svg.stem: svg for svg in sorted(paths.vectorize_dir.glob("U+*.svg"))}
    if not svgs:
        drawn = any(paths.generate_dir.glob("U+*.png"))
        raise StepNeeded(
            f"no outlines in {paths.vectorize_dir}",
            "vectorize" if drawn else "generate",
        )
    check_glyphs(paths)
    # `vectorize` removes it while it traces everything again.
    if not paths.vectorization_record.is_file():
        raise StepNeeded("vectorize did not finish", "vectorize")
    pngs = {png.stem: png for png in paths.generate_dir.glob("U+*.png")}
    untraced = [
        stem
        for stem, png in pngs.items()
        if stem not in svgs or svgs[stem].stat().st_mtime_ns < png.stat().st_mtime_ns
    ]
    if untraced:
        raise StepNeeded(
            f"{plural(len(untraced), 'glyph')} drawn after the last tracing",
            "vectorize",
        )
    if alone := svgs.keys() - pngs.keys():
        warn(
            "package",
            f"{plural(len(alone), 'outline')} without a glyph image, added as they "
            "are: delete their SVGs to leave them out",
        )
    return {int(stem.removeprefix("U+"), base=16): svg for stem, svg in svgs.items()}


def pixels_to_font(
    renderer: GlyphRenderer, fonts: FontStack, advance: int
) -> Transform:
    """Undo the rendering: SVG pixels (y down) to font units (y up)."""
    any_glyph = next(
        glyph for c in sorted(fonts.codepoints()) if (glyph := fonts.glyph(c))
    )
    added = replace(any_glyph, advance=advance)
    flip = (1, 0, 0, -1, 0, renderer.image_size)
    return renderer.transform(added).inverse().transform(flip)


def read_outline(svg: Path, to_font: Transform, clockwise: bool) -> RecordingPen:
    """The contours of an SVG from `vectorize`, in font units.

    Outer contours run `clockwise` as in TrueType, or the other way as in CFF.
    """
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
