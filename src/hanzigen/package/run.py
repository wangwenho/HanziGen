"""A copy of the target font with the traced glyphs.

Every outline in `vectorize/` is used; the target font is never changed. The
copy keeps its format and volumes. Characters it has keep their glyphs unless
`package.replace_existing` is set, and a glyph shared by several characters is
left to the others. What does not fit (65,535 glyphs a font) goes into further
fonts, one plane each.
"""

import shutil
from functools import cache, partial
from pathlib import Path

from fontTools.ttLib import TTFont

from hanzigen.config import Config
from hanzigen.files import remove_unfinished, written_whole
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack, open_target
from hanzigen.package import volumes
from hanzigen.package.license import check_family_name, license_files
from hanzigen.package.naming import rename, warn_of_stale
from hanzigen.package.outlines import current_outlines, pixels_to_font
from hanzigen.package.writers import (
    Outcome,
    keep_only_notdef,
    read_metrics,
    write_glyphs,
)
from hanzigen.paths import RunPaths
from hanzigen.records import check_model
from hanzigen.terminal import done, hint, plural, say, warn


def package(config: Config) -> None:
    check_model(config)
    paths = RunPaths(config.name)
    outlines = current_outlines(paths)
    fonts = open_target(config.font.target)
    sources = volumes.packageable_fonts(fonts)
    family = config.package.family_name
    for source in sources:
        check_family_name(source, family)

    found = {c: fonts.glyph(c) for c in outlines}
    new = [c for c, glyph in found.items() if glyph is None]
    present = {c: glyph.path for c, glyph in found.items() if glyph is not None}
    # The file with the most characters of the Basic Multilingual Plane comes
    # first: it gets the plain name, and is the model for any further one.
    targets = sorted(map(volumes.survey, sources), key=lambda v: -v.han[0])
    primary = targets[0].source
    with TTFont(primary) as font:
        if read_metrics(font) is None:
            raise ValueError("the target font has no Han characters")
    full: list[int] = []
    if config.package.replace_existing:
        for volume in targets:
            own = sorted(c for c, path in present.items() if path == volume.source)
            full += volumes.plan_replacements(volume, own)
    files = volumes.distribute(sorted(new), targets, volumes.MAX_GLYPHS - 1)

    output = paths.package_dir
    output.mkdir(parents=True, exist_ok=True)
    remove_unfinished(output)
    written, outcome = [], Outcome()
    for index, volume in enumerate(files, start=1):
        font = TTFont(volume.source)
        suffix = ".otf" if "CFF " in font else ".ttf"
        if volume.emptied:
            keep_only_notdef(font)
        if volume.added or volume.replaced:
            _fill(font, volume, primary, outlines, config, outcome)
        rename(font, family, index)
        number = "" if index == 1 else f"-{index}"
        path = output / f"{family}{number}{suffix}"
        with written_whole(path) as unfinished:
            font.save(unfinished)
        written.append(path)
        detail = f"{plural(len(volume.added), 'character')} added"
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
            f"{plural(len(present), 'outline')} skipped, as the font has the character "
            "(package.replace_existing replaces it)",
        )
    for codepoints, what in (
        (outcome.empty, "added without an outline"),
        (outcome.kept, "kept as before, as the new outline is empty"),
        (full, "kept as before, as there is no room for another"),
    ):
        if codepoints:
            examples = "".join(chr(c) for c in codepoints[:10])
            warn("package", f"{plural(len(codepoints), 'glyph')} {what} ({examples})")
    warn_of_stale(output, written, family)
    hint("package", "check the license of the original font before sharing the new one")


def _fill(
    font: TTFont,
    volume: volumes.Volume,
    primary: Path,
    outlines: dict[int, Path],
    config: Config,
    outcome: Outcome,
) -> None:
    """Add and replace the glyphs of `volume` in its copy."""
    # A file without Chinese characters has no size of its own for them.
    shape = volume.source if volume.han or volume.emptied else primary
    with TTFont(shape) as measured:
        metrics = read_metrics(measured)
    assert metrics
    stack = FontStack(shape)
    renderer = GlyphRenderer(stack, config.data.image_size, config.data.padding)
    write_glyphs(
        font,
        volume,
        outlines,
        cache(partial(pixels_to_font, renderer, stack)),
        metrics,
        config.package.curve_error_units,
        outcome,
    )
