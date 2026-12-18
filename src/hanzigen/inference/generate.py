"""Draw the glyphs the target font is missing.

Only `outputs/<name>/model` is read. Glyphs are saved as
`outputs/<name>/glyphs/png/U+XXXX.png`; existing files are kept.
"""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import torch
import yaml
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from torchvision.transforms.functional import to_pil_image

from hanzigen.charsets.registry import load_charset
from hanzigen.config import Config
from hanzigen.data.dataset import render_tensor
from hanzigen.fonts.coverage import reference_codepoint
from hanzigen.fonts.jigmo import check_reference
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.models import latent
from hanzigen.models.diffusion import sample
from hanzigen.models.factory import load_vqvae
from hanzigen.paths import RunPaths
from hanzigen.training.record import (
    check_record,
    fingerprint,
    font_files,
    save_record,
    vqvae_fingerprint,
)
from hanzigen.training.run import LATENT_FILE, select_gpu

# What has to be as it was in training for the model to make sense.
TRAINED_WITH = (
    "font.target",
    "font.reference",
    "data.img_size",
    "data.padding",
    "data.vertical_center",
    "font_files",
)


def check_model(config: Config) -> None:
    """Raise unless `model/` is complete and was trained with these fonts and
    rendering settings."""
    paths = RunPaths(config.name)
    vqvae_stage, unet_stage = paths.stage("vqvae"), paths.stage("ldm")
    if not (vqvae_stage.finished.is_file() and unet_stage.finished.is_file()):
        raise FileNotFoundError(
            f"no finished model in {paths.model_dir}. Run train-vqvae and "
            "train-ldm first."
        )
    check_reference(config.font.reference)
    check_record(
        config.model_dump(mode="json") | {"font_files": font_files(config)},
        unet_stage.finished,
        "the model",
        TRAINED_WITH,
        "Change them back, or use another name and train again.",
    )
    trained = yaml.safe_load(unet_stage.finished.read_text(encoding="utf-8"))
    if trained["vqvae_sha256"] != vqvae_fingerprint(vqvae_stage.model):
        raise ValueError(
            f"{vqvae_stage.model} is not the VQ-VAE that {unet_stage.model} was "
            "trained with."
        )


def generate(config: Config) -> None:
    check_model(config)
    paths = RunPaths(config.name)
    vqvae_stage, unet_stage = paths.stage("vqvae"), paths.stage("ldm")
    vqvae_sha256 = vqvae_fingerprint(vqvae_stage.model)

    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    codepoints, sources = _glyphs_to_draw(config, target, reference)

    output = paths.glyphs_dir
    _check_output(
        output,
        {
            "unet_sha256": fingerprint(
                unet_stage.model / "diffusion_pytorch_model.safetensors"
            ),
            "vqvae_sha256": vqvae_sha256,
            "sample_steps": config.inference.sample_steps,
            "seed": config.inference.seed,
        },
    )
    png = output / "png"
    png.mkdir(parents=True, exist_ok=True)
    todo = [c for c in codepoints if not (png / f"U+{c:04X}.png").is_file()]
    print(
        f"{len(todo):,} glyphs to draw, {len(codepoints) - len(todo):,} already in {png}"
    )
    if not todo:
        return

    draw = load_drawer(config, config.inference.sample_steps, config.inference.seed)
    renderer = GlyphRenderer(reference, config.data.img_size, config.data.padding)
    size = config.inference.batch_size
    for start in range(0, len(todo), size):
        batch = todo[start : start + size]
        images = torch.stack([render_tensor(renderer, sources[c]) for c in batch])
        for codepoint, glyph in zip(batch, draw(images, batch).cpu(), strict=True):
            _save(glyph, png / f"U+{codepoint:04X}.png")
        print(f"{start + len(batch):,}/{len(todo):,}", flush=True)
    print(f"Glyphs saved to {png}")


def load_drawer(
    config: Config, steps: int, seed: int
) -> Callable[[torch.Tensor, list[int]], torch.Tensor]:
    """The trained model as a function: reference images and their code points
    in, drawn glyphs in [-1, 1] out."""
    paths = RunPaths(config.name)
    vqvae_stage, unet_stage = paths.stage("vqvae"), paths.stage("ldm")
    select_gpu(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vqvae = load_vqvae(vqvae_stage.model).to(device).eval()
    unet = UNet2DModel.from_pretrained(unet_stage.model).to(device).eval()
    scheduler = cast(
        "DDIMScheduler",
        DDIMScheduler.from_pretrained(paths.model_dir / "scheduler"),
    )
    stats = latent.LatentStats.load(vqvae_stage.model / LATENT_FILE)

    def draw(references: torch.Tensor, codepoints: list[int]) -> torch.Tensor:
        condition = latent.encode(vqvae, references.to(device))
        condition = (condition - stats.shift) * stats.scale
        drawn = sample(
            unet,
            scheduler,
            condition,
            codepoints,
            steps=steps,
            seed=seed,
        )
        return latent.decode(vqvae, drawn / stats.scale + stats.shift).clamp(-1, 1)

    return draw


def _glyphs_to_draw(
    config: Config, target: FontStack, reference: FontStack
) -> tuple[list[int], dict[int, int]]:
    """The code points to draw, and which code point of the reference font shows
    each. `inference.chars` names them; otherwise what the target lacks."""
    if config.inference.chars:
        wanted = sorted({ord(c) for c in config.inference.chars if not c.isspace()})
    else:
        charset = load_charset(*config.inference.charset)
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


def _check_output(output: Path, settings: dict) -> None:
    """Keep glyphs of different models or settings out of one folder."""
    record = output / "generation.yaml"
    if record.is_file():
        check_record(
            settings,
            record,
            "the glyphs in this folder",
            tuple(settings),
            f"Change them back, use another name, or delete {output}.",
        )
    else:
        save_record(settings, record)


def _save(glyph: torch.Tensor, path: Path) -> None:
    # Written under another name first: a half written file would be kept.
    partial = path.with_suffix(".part")
    to_pil_image((glyph + 1) / 2).save(partial, format="PNG")
    partial.replace(path)
