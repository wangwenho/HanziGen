"""Draw the glyphs the target font is missing, or all of the charsets.

Only the `model/` folders of the two stages are read. Glyphs are saved as
`outputs/<name>/generate/U+XXXX.png`; existing files are kept, so deleting one
draws it again. The noise comes from `generate.seed` and the character, so the
same seed gives nearly the same glyph.
"""

import torch
from torchvision.transforms.functional import to_pil_image

from hanzigen import hardware
from hanzigen.charsets import load_charset
from hanzigen.config import Config
from hanzigen.dataset.pairs import render_tensor
from hanzigen.files import remove_unfinished, written_whole
from hanzigen.fonts.coverage import reference_codepoint
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack, open_target
from hanzigen.inference.drawer import load_drawer
from hanzigen.paths import RunPaths
from hanzigen.records import (
    check_glyphs,
    check_model,
    model_fingerprints,
    save_record,
)
from hanzigen.terminal import Bar, done, hint, say, warn


def generate(config: Config) -> None:
    """Draw what the charsets ask for and is not drawn yet."""
    check_model(config)
    paths = RunPaths(config.name)

    target = open_target(config.font.target)
    reference = FontStack(config.font.reference)
    codepoints, sources = _glyphs_to_draw(config, target, reference)

    # Glyphs of different models never share the folder.
    if paths.glyph_model_record.is_file():
        check_glyphs(paths)
    else:
        save_record(model_fingerprints(paths), paths.glyph_model_record)
    png = paths.generate_dir
    png.mkdir(parents=True, exist_ok=True)
    remove_unfinished(png)
    todo = [c for c in codepoints if not (png / f"U+{c:04X}.png").is_file()]
    kept = len(codepoints) - len(todo)
    say("generate", f"{len(todo):,} to draw, {kept:,} already there")

    if todo:
        say("generate", f"drawing on {hardware.describe(config.hardware)}")
        draw = load_drawer(config, config.generate.sample_steps, config.generate.seed)
        renderer = GlyphRenderer(reference, config.data.image_size, config.data.padding)
        size = config.generate.batch_size
        with Bar("generate", len(todo), "drawing") as bar:
            for start in range(0, len(todo), size):
                batch = todo[start : start + size]
                images = torch.stack(
                    [render_tensor(renderer, sources[c]) for c in batch]
                )
                drawn = draw(images, batch).cpu()
                for codepoint, glyph in zip(batch, drawn, strict=True):
                    with written_whole(png / f"U+{codepoint:04X}.png") as partial:
                        to_pil_image((glyph + 1) / 2).save(partial, format="PNG")
                bar.advance(len(batch))
        done("generate", png)
    if codepoints:
        hint(
            "generate",
            f"to redraw a glyph, change generate.seed and delete its PNG in {png}",
        )


def _glyphs_to_draw(
    config: Config, target: FontStack, reference: FontStack
) -> tuple[list[int], dict[int, int]]:
    """The code points to draw, and which code point of the reference font shows
    each: the characters of `generate.charsets` that the target lacks, or all of
    them without `generate.missing_only`."""
    charset = load_charset(*config.generate.charsets)
    missing_only = config.generate.missing_only
    wanted = [c for c in charset if not missing_only or target.glyph(c) is None]
    sources = {}
    for codepoint in wanted:
        source = reference_codepoint(reference, codepoint)
        if source is not None:
            sources[codepoint] = source
    skipped = [c for c in wanted if c not in sources]
    if skipped:
        examples = "".join(chr(c) for c in skipped[:10])
        warn(
            "generate",
            f"skipping {len(skipped):,} characters the reference font cannot draw "
            f"({examples})",
        )
    return [c for c in wanted if c in sources], sources
