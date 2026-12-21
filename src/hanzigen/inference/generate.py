"""Draw the glyphs the target font is missing.

Only `outputs/<name>/model` is read. Glyphs are saved as
`outputs/<name>/glyphs/png/U+XXXX.png`; existing files are kept.
"""

import torch
from torchvision.transforms.functional import to_pil_image

from hanzigen.charsets.registry import load_charset
from hanzigen.config import Config
from hanzigen.dataset.pairs import render_tensor
from hanzigen.files import remove_unfinished, written_whole
from hanzigen.fonts.coverage import reference_codepoint
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.inference.drawer import load_drawer
from hanzigen.paths import RunPaths
from hanzigen.training.record import (
    check_model,
    check_record,
    fingerprint,
    save_record,
    vqvae_fingerprint,
)


def generate(config: Config) -> None:
    check_model(config)
    paths = RunPaths(config.name)
    vqvae_stage, unet_stage = paths.stage("vqvae"), paths.stage("ldm")

    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    codepoints, sources = _glyphs_to_draw(config, target, reference)

    _check_output(
        paths,
        {
            "unet_sha256": fingerprint(unet_stage.weights),
            "vqvae_sha256": vqvae_fingerprint(vqvae_stage),
            "sample_steps": config.generate.sample_steps,
            "seed": config.generate.seed,
        },
    )
    png = paths.png_dir
    png.mkdir(parents=True, exist_ok=True)
    remove_unfinished(png)
    todo = [c for c in codepoints if not (png / f"U+{c:04X}.png").is_file()]
    print(
        f"{len(todo):,} glyphs to draw, {len(codepoints) - len(todo):,} already in {png}"
    )
    if not todo:
        return

    draw = load_drawer(config, config.generate.sample_steps, config.generate.seed)
    renderer = GlyphRenderer(reference, config.data.img_size, config.data.padding)
    size = config.generate.batch_size
    for start in range(0, len(todo), size):
        batch = todo[start : start + size]
        images = torch.stack([render_tensor(renderer, sources[c]) for c in batch])
        for codepoint, glyph in zip(batch, draw(images, batch).cpu(), strict=True):
            with written_whole(png / f"U+{codepoint:04X}.png") as partial:
                to_pil_image((glyph + 1) / 2).save(partial, format="PNG")
        print(f"{start + len(batch):,}/{len(todo):,}", flush=True)
    print(f"Glyphs saved to {png}")


def _glyphs_to_draw(
    config: Config, target: FontStack, reference: FontStack
) -> tuple[list[int], dict[int, int]]:
    """The code points to draw, and which code point of the reference font shows
    each: the characters of `generate.charset` that the target lacks."""
    charset = load_charset(*config.generate.charset)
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


def _check_output(paths: RunPaths, settings: dict) -> None:
    """Keep glyphs of different models or settings out of one folder."""
    record = paths.generation_record
    if record.is_file():
        check_record(
            settings,
            record,
            "the glyphs in this folder",
            tuple(settings),
            f"Change them back, use another name, or delete {paths.glyphs_dir}.",
        )
    else:
        save_record(settings, record)
