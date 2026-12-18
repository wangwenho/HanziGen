"""Draw the disputed stage D comparisons on validation glyphs.

    uv run python configs/experiments/stage_d/compare_samples.py

Run it from the repository root, after the stage D evaluations (per-glyph scores are
read from there, and from the stage B seed evaluation for the baseline). Generation
is the same as in `stage_b/evaluate.py`: best model of each run, fp32, 50-step DDIM,
sampler noise seed 0, so the images are the ones that were scored. It needs the GPU
for a short time (inference only).

Baseline everywhere: VQ-b, U-L, lr 5e-4, 200 epochs. The glyphs are the 16 held-out
glyphs stage B drew (numpy seed 0, fixed before any stage D result).

Written to outputs/_experiments/stage_d/samples/:

* `blind_<name>_<n>.png`: target, A, B without labels; which side is which is drawn
  per glyph with numpy seed 1 and recorded in `blind_key.json`. Judge these first.
* `variants.png`: reference, target, baseline, lr 3e-4, VQ-a, 400 epochs
  (training seed 2027), labelled with LPIPS and `T` / `-` (simplified topology).
* `lr_seeds.png`: 8 of the glyphs by all three training seeds of both rates.
* `lr_extremes.png`: the held-out glyphs where the two rates differ most (4 each
  way, LPIPS averaged over the three seeds). Picked BECAUSE they differ.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

STAGE_B = Path(__file__).resolve().parents[1] / "stage_b"
sys.path.insert(0, str(STAGE_B))
from evaluate import load_val_set  # ty: ignore[import-not-found]

from hanzigen.training.run import EVAL_GLYPHS

# The stage B script has the same file name as this one, so load it by path.
_spec = importlib.util.spec_from_file_location(
    "stage_b_samples", STAGE_B / "compare_samples.py"
)
assert _spec and _spec.loader
_stage_b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stage_b)
generate, paste = _stage_b.generate, _stage_b.paste
truth_and_reference = _stage_b.truth_and_reference

EVAL = Path("outputs/_experiments/stage_d/eval")
BASELINE_CSV = Path("outputs/_experiments/stage_b/seeds/eval_per_glyph.csv")
OUT = Path("outputs/_experiments/stage_d/samples")
BASE = ["exp-unet-l", "exp-unet-l-s2028", "exp-unet-l-s2029"]
LOW_LR = ["exp-d-lr3e4-s2027", "exp-d-lr3e4-s2028", "exp-d-lr3e4-s2029"]
VQ_A = "exp-d-vqa-s2027"
LONG = "exp-d-ep400-s2027"
BLIND = {"lr": LOW_LR[0], "vq": VQ_A, "epochs": LONG}  # each against BASE[0]
BLIND_CELL = 256
CELL, LABEL = 176, 14  # the values paste() uses


def load_scores() -> dict[tuple[str, int], dict[str, float]]:
    """{(run, codepoint): {lpips, topology_match}} of the raw weights."""
    scores = {}
    for path in [BASELINE_CSV, *sorted(EVAL.glob("*/eval_per_glyph.csv"))]:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if int(row["seed"]) != 0:
                    continue
                code = int(row["codepoint"].removeprefix("U+"), 16)
                scores[(row["run"], code)] = {
                    "lpips": float(row["lpips"]),
                    "topology_match": float(row["topology_match"]),
                }
    return scores


def label(scores, run: str, code: int) -> str:
    entry = scores[(run, code)]
    return f"{entry['lpips']:.3f} {'T' if entry['topology_match'] else '-'}"


def draw_rows(path: Path, rows: list[list[tuple[torch.Tensor, str]]]) -> None:
    height = LABEL + CELL + LABEL
    canvas = Image.new("L", (len(rows[0]) * CELL, len(rows) * height + 4), 255)
    for y, row in enumerate(rows):
        for x, (image, top) in enumerate(row):
            paste(canvas, image, x * CELL, y * height, top)
    canvas.save(path)
    print(f"Wrote {path}")


def draw_blind(name: str, run: str, codes, generated, truth) -> list[dict]:
    """Target, A, B per row, 8 rows per image. Returns the key."""
    picker = np.random.default_rng([1, list(BLIND).index(name)])
    key = []
    for page, start in enumerate(range(0, len(codes), 8), start=1):
        chunk = codes[start : start + 8]
        height = BLIND_CELL + 18
        canvas = Image.new("L", (3 * BLIND_CELL + 24, len(chunk) * height), 255)
        draw = ImageDraw.Draw(canvas)
        for row, code in enumerate(chunk):
            swapped = bool(picker.integers(2))
            sides = [run, BASE[0]] if swapped else [BASE[0], run]
            key.append({"glyph": start + row + 1, "A": sides[0], "B": sides[1]})
            y = row * height
            draw.text((2, y + 2), f"#{start + row + 1} target / A / B", fill=0)
            images = [truth[code], *(generated[side][code] for side in sides)]
            for column, image in enumerate(images):
                array = ((image[0].numpy() + 1) * 127.5).round().astype(np.uint8)
                picture = Image.fromarray(array).resize(
                    (BLIND_CELL, BLIND_CELL), Image.Resampling.LANCZOS
                )
                canvas.paste(picture, (column * (BLIND_CELL + 12), y + 18))
            draw.line((0, y, canvas.width, y), fill=128)
        path = OUT / f"blind_{name}_{page}.png"
        canvas.save(path)
        print(f"Wrote {path}")
    return key


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()

    _, ordered = load_val_set(BASE[0])
    held_out = ordered[EVAL_GLYPHS:]
    picker = np.random.default_rng(0)
    codes = [held_out[i] for i in picker.choice(len(held_out), 16, replace=False)]

    gap = {
        c: np.mean([scores[(r, c)]["lpips"] for r in LOW_LR])
        - np.mean([scores[(r, c)]["lpips"] for r in BASE])
        for c in held_out
    }
    by_gap = sorted(held_out, key=gap.__getitem__)
    extremes = by_gap[:4] + by_gap[-4:][::-1]

    wanted = sorted(set(codes) | set(extremes))
    runs = [*BASE, *LOW_LR, VQ_A, LONG]
    generated = {run: generate(run, wanted, device) for run in runs}
    truth, ref = truth_and_reference(BASE[0], wanted)

    keys = {
        name: draw_blind(name, run, codes, generated, truth)
        for name, run in BLIND.items()
    }
    (OUT / "blind_key.json").write_text(json.dumps(keys, indent=2), encoding="utf-8")

    columns = [
        ("base 5e-4", BASE[0]),
        ("lr 3e-4", LOW_LR[0]),
        ("VQ-a", VQ_A),
        ("400 ep", LONG),
    ]
    draw_rows(
        OUT / "variants.png",
        [
            [(ref[c], f"ref U+{c:04X}"), (truth[c], "target")]
            + [(generated[r][c], f"{n} {label(scores, r, c)}") for n, r in columns]
            for c in codes
        ],
    )

    def seed_row(code: int) -> list[tuple[torch.Tensor, str]]:
        row = [(truth[code], f"target U+{code:04X}")]
        for family, group in (("5e-4", BASE), ("3e-4", LOW_LR)):
            row += [
                (generated[run][code], f"{family} {seed} {label(scores, run, code)}")
                for seed, run in zip((2027, 2028, 2029), group, strict=True)
            ]
        return row

    draw_rows(OUT / "lr_seeds.png", [seed_row(c) for c in codes[:8]])
    draw_rows(OUT / "lr_extremes.png", [seed_row(c) for c in extremes])

    print("glyphs (random):", " ".join(chr(c) for c in codes))
    print("glyphs (extremes, 3e-4 better first):", " ".join(chr(c) for c in extremes))
    better = sum(gap[c] < 0 for c in held_out)
    print(f"3e-4 has the lower 3-seed mean LPIPS on {better} of {len(held_out)} glyphs")


if __name__ == "__main__":
    main()
