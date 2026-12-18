"""Draw U-L and U-S generations side by side on validation glyphs.

    uv run python configs/experiments/stage_b/compare_samples.py

Run it from the repository root, after `evaluate.py --seeds 1 --out
outputs/_experiments/stage_b/seeds ...` (the per-glyph scores are read from there
to label the images). Generation is the same as in `evaluate.py`: best model of
each run, fp32, 50-step DDIM, sampler noise seed 0 (the noise depends only on the
glyph, so the images are the ones that were scored). It needs the GPU for a short
time (inference only).

Three images are written to outputs/_experiments/stage_b/seeds/:

* `samples_random.png`: 16 held-out glyphs drawn at random (numpy seed 0, fixed
  before looking at any result). Columns: reference, target, U-L, U-S, both from
  the first training seed (2027). The number under a generated glyph is its LPIPS,
  `T` / `-` says whether its simplified topology matches the target.
* `samples_extremes.png`: the held-out glyphs where one model beats the other by
  the most (4 each way, seed 2027 pair). These are picked BECAUSE they differ, so
  they show the extremes, not the typical case.
* `samples_seeds.png`: 6 of the random glyphs drawn by all three training seeds of
  both models, to see how much a model varies with its seed.
"""

import csv
import json
from pathlib import Path
from typing import cast

import numpy as np
import torch
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from PIL import Image, ImageDraw
from torch.utils.data import default_collate

from hanzigen.models import latent
from hanzigen.models.diffusion import sample
from hanzigen.models.factory import load_vqvae
from hanzigen.paths import RunPaths
from hanzigen.training.ldm import SAMPLE_STEPS
from hanzigen.training.run import EVAL_GLYPHS

OUT = Path("outputs/_experiments/stage_b/seeds")
LARGE = ["exp-unet-l", "exp-unet-l-s2028", "exp-unet-l-s2029"]
SMALL = ["exp-unet-s", "exp-unet-s-s2028", "exp-unet-s-s2029"]
CELL = 176  # pixels per glyph in the figures
LABEL = 14  # pixels of text above or below a glyph
RANDOM_COUNT = 16
EXTREME_COUNT = 4
SEED_GLYPHS = 6


def load_scores() -> dict[tuple[str, int], dict[str, float]]:
    """{(run, codepoint): {lpips, topology_match}} for sampler seed 0."""
    scores = {}
    with (OUT / "eval_per_glyph.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row["seed"]) == 0:
                code = int(row["codepoint"].removeprefix("U+"), 16)
                scores[(row["run"], code)] = {
                    "lpips": float(row["lpips"]),
                    "topology_match": float(row["topology_match"]),
                }
    return scores


@torch.no_grad()
def generate(run: str, codepoints: list[int], device: str) -> dict[int, torch.Tensor]:
    """The target glyph drawn from the reference glyph, by the model of `run`."""
    from evaluate import load_val_set  # sibling script

    paths = RunPaths(run)
    model_dir = paths.stage("ldm").model
    dataset, all_codes = load_val_set(run)
    vqvae = load_vqvae(paths.stage("vqvae").model).to(device).eval()
    unet = UNet2DModel.from_pretrained(model_dir / "unet").to(device).eval()
    scheduler = cast(
        "DDIMScheduler", DDIMScheduler.from_pretrained(model_dir / "scheduler")
    )
    stats = json.loads((model_dir / "latent.json").read_text(encoding="utf-8"))
    shift, scale = stats["shift"], stats["scale"]

    pairs = default_collate([dataset[all_codes.index(c)] for c in codepoints])
    reference = pairs["reference"].to(device)
    start = (latent.encode(vqvae, reference) - shift) * scale
    drawn = sample(unet, scheduler, start, codepoints, steps=SAMPLE_STEPS, seed=0)
    images = latent.decode(vqvae, drawn / scale + shift).clamp(-1, 1).cpu()
    return {c: image for c, image in zip(codepoints, images, strict=True)}


def truth_and_reference(run: str, codepoints: list[int]):
    from evaluate import load_val_set

    dataset, all_codes = load_val_set(run)
    pairs = default_collate([dataset[all_codes.index(c)] for c in codepoints])
    return (
        {c: t for c, t in zip(codepoints, pairs["target"], strict=True)},
        {c: r for c, r in zip(codepoints, pairs["reference"], strict=True)},
    )


def to_picture(image: torch.Tensor) -> Image.Image:
    array = ((image[0].numpy() + 1) * 127.5).round().astype(np.uint8)
    return Image.fromarray(array).resize((CELL, CELL), Image.Resampling.LANCZOS)


def paste(canvas, image, x, y, top: str = "", bottom: str = "") -> None:
    draw = ImageDraw.Draw(canvas)
    if top:
        draw.text((x + 2, y), top, fill=0)
    canvas.paste(to_picture(image), (x, y + LABEL))
    if bottom:
        draw.text((x + 2, y + LABEL + CELL), bottom, fill=0)


def note(scores, run: str, code: int) -> str:
    entry = scores[(run, code)]
    mark = "T" if entry["topology_match"] else "-"
    return f"{entry['lpips']:.3f} {mark}"


def draw_comparison(path: Path, codes: list[int], generated, truth, ref, scores):
    """Per glyph: reference, target, U-L, U-S; two glyphs per row."""
    columns = ("ref", "target", "U-L", "U-S")
    per_row = 2
    rows = -(-len(codes) // per_row)
    height = LABEL + CELL + LABEL
    width = per_row * len(columns) * CELL + (per_row - 1) * 12
    canvas = Image.new("L", (width, rows * height + 4), 255)
    for index, code in enumerate(codes):
        x0 = (index % per_row) * (len(columns) * CELL + 12)
        y = (index // per_row) * height
        tiles = (
            (ref[code], f"ref U+{code:04X}", ""),
            (truth[code], "target", ""),
            (generated[LARGE[0]][code], f"U-L {note(scores, LARGE[0], code)}", ""),
            (generated[SMALL[0]][code], f"U-S {note(scores, SMALL[0], code)}", ""),
        )
        for column, (image, top, bottom) in enumerate(tiles):
            paste(canvas, image, x0 + column * CELL, y, top, bottom)
    canvas.save(path)
    print(f"Wrote {path}")


def draw_seeds(path: Path, codes: list[int], generated, truth, scores):
    """Per glyph a row: target, U-L x 3 seeds, U-S x 3 seeds."""
    height = LABEL + CELL + LABEL
    canvas = Image.new("L", ((1 + 6) * CELL, len(codes) * height + 4), 255)
    for row, code in enumerate(codes):
        y = row * height
        paste(canvas, truth[code], 0, y, f"target U+{code:04X}")
        for column, run in enumerate(LARGE + SMALL, start=1):
            family = "U-L" if run in LARGE else "U-S"
            seed = 2027 + (LARGE + SMALL).index(run) % 3
            paste(
                canvas,
                generated[run][code],
                column * CELL,
                y,
                f"{family} {seed} {note(scores, run, code)}",
                "",
            )
    canvas.save(path)
    print(f"Wrote {path}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = load_scores()
    from evaluate import load_val_set

    _, ordered = load_val_set(LARGE[0])
    held_out = ordered[EVAL_GLYPHS:]

    picker = np.random.default_rng(0)
    random_codes = [
        held_out[i] for i in picker.choice(len(held_out), RANDOM_COUNT, replace=False)
    ]
    gap = {
        c: scores[(SMALL[0], c)]["lpips"] - scores[(LARGE[0], c)]["lpips"]
        for c in held_out
    }
    by_gap = sorted(held_out, key=gap.__getitem__)
    extreme_codes = by_gap[-EXTREME_COUNT:][::-1] + by_gap[:EXTREME_COUNT]

    wanted = sorted(set(random_codes) | set(extreme_codes))
    generated = {run: generate(run, wanted, device) for run in LARGE + SMALL}
    truth, ref = truth_and_reference(LARGE[0], wanted)

    draw_comparison(
        OUT / "samples_random.png", random_codes, generated, truth, ref, scores
    )
    draw_comparison(
        OUT / "samples_extremes.png", extreme_codes, generated, truth, ref, scores
    )
    draw_seeds(
        OUT / "samples_seeds.png", random_codes[:SEED_GLYPHS], generated, truth, scores
    )

    print("glyphs (random):", " ".join(chr(c) for c in random_codes))
    print(
        "glyphs (extremes, U-L much better first):",
        " ".join(chr(c) for c in extreme_codes),
    )


if __name__ == "__main__":
    main()
