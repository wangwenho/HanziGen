"""Draw the glyphs the target font is missing.

Only `outputs/<name>/model` is read. Glyphs are saved as
`outputs/<name>/glyphs/png/U+XXXX.png`; existing files are kept, so deleting one
draws it again, with the current `generate` settings. Each PNG notes the settings
that drew it.
"""

from pathlib import Path

import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from torchvision.transforms.functional import to_pil_image

from hanzigen.charsets import load_charset
from hanzigen.config import Config
from hanzigen.dataset.pairs import render_tensor
from hanzigen.files import remove_unfinished, written_whole
from hanzigen.fonts.coverage import reference_codepoint
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.inference.drawer import load_drawer
from hanzigen.paths import RunPaths
from hanzigen.training.record import (
    check_glyphs,
    check_model,
    model_fingerprints,
    save_record,
)


def generate(config: Config) -> None:
    """Draw what is missing from the charset and not drawn yet."""
    check_model(config)
    paths = RunPaths(config.name)

    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    codepoints, sources = _glyphs_to_draw(config, target, reference)

    # Glyphs of different models never share the folder.
    if paths.generation_record.is_file():
        check_glyphs(paths)
    else:
        save_record(model_fingerprints(paths), paths.generation_record)
    png = paths.png_dir
    png.mkdir(parents=True, exist_ok=True)
    remove_unfinished(png)
    todo = [c for c in codepoints if not (png / f"U+{c:04X}.png").is_file()]
    kept = [png / f"U+{c:04X}.png" for c in sorted(set(codepoints) - set(todo))]
    print(f"{len(todo):,} glyphs to draw, {len(kept):,} already in {png}")
    settings = {
        "seed": str(config.generate.seed),
        "sample_steps": str(config.generate.sample_steps),
    }
    if others := sum(_drawn_otherwise(path, settings) for path in kept):
        print(
            f"{others:,} of those were drawn with another seed or sample_steps and "
            "are kept. To draw them again, delete their PNGs."
        )
    if not todo:
        return
    info = PngInfo()
    for key, value in settings.items():
        info.add_text(key, value)

    draw = load_drawer(config, config.generate.sample_steps, config.generate.seed)
    renderer = GlyphRenderer(reference, config.data.img_size, config.data.padding)
    size = config.generate.batch_size
    for start in range(0, len(todo), size):
        batch = todo[start : start + size]
        images = torch.stack([render_tensor(renderer, sources[c]) for c in batch])
        for codepoint, glyph in zip(batch, draw(images, batch).cpu(), strict=True):
            with written_whole(png / f"U+{codepoint:04X}.png") as partial:
                image = to_pil_image((glyph + 1) / 2)
                image.save(partial, format="PNG", pnginfo=info)
        print(f"{start + len(batch):,}/{len(todo):,}", flush=True)
    print(f"Glyphs saved to {png}")


def _drawn_otherwise(path: Path, settings: dict[str, str]) -> bool:
    """True if the PNG notes settings other than these."""
    with Image.open(path) as image:
        return any(
            image.info.get(key, value) != value for key, value in settings.items()
        )


def _glyphs_to_draw(
    config: Config, target: FontStack, reference: FontStack
) -> tuple[list[int], dict[int, int]]:
    """The code points to draw, and which code point of the reference font shows
    each: the characters of `generate.charset` that the target lacks."""
    charset = load_charset(config.generate.charset)
    wanted = [c for c in charset if target.glyph(c) is None]
    sources = {}
    for codepoint in wanted:
        source = reference_codepoint(reference, codepoint)
        if source is not None:
            sources[codepoint] = source
    skipped = [c for c in wanted if c not in sources]
    if skipped:
        examples = "".join(chr(c) for c in skipped[:10])
        print(
            f"Skipping {len(skipped):,} characters the reference font cannot draw "
            f"({examples})"
        )
    return [c for c in wanted if c in sources], sources
