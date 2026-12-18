"""Evaluate the best stage A VQ-VAEs on the validation glyphs.

    uv run python configs/experiments/stage_a/evaluate.py
    uv run python configs/experiments/stage_a/evaluate.py exp-vq-a exp-vq-b

Run it from the repository root. For every run it loads `outputs/<run>/vqvae/model`
(the checkpoint with the best `val/loss`) and the glyphs listed in
`outputs/<run>/splits/val.txt`, renders them the way training did, and measures:

* LPIPS between the restored and the original image, computed by
  `hanzigen.training.ldm.perceptual_distance`, the function behind the LDM's
  `val/lpips`;
* SSIM, with `data_range=2` because the images are in [-1, 1];
* IoU of the ink after thresholding both images at 0 (ink is below 0);
* the share of the original ink that is lost and of the restored ink that is
  invented;
* how often the number of ink components (a broken or glued stroke) or of holes
  differs from the original;
* codebook usage: how many codes the validation latents use, and their perplexity.

Target and reference glyphs are reported separately: the LDM needs both, but the
target restoration is the floor for what the LDM can generate.

Results go to `outputs/_experiments/stage_a/` as `eval.md` (tables), `eval.json`
(aggregates) and `eval_per_glyph.csv` (one row per glyph and font, for paired
comparisons).

The paired bootstrap interval only reflects which validation glyphs were drawn.
It is NOT the training noise of a configuration: that needs extra seeds
(docs/v2_model_exp.md, section 5.5).
"""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import torch
from diffusers.models.autoencoders.vq_model import VQModel
from scipy import ndimage
from torch.utils.data import DataLoader, default_collate
from torchmetrics.functional.image import structural_similarity_index_measure

from hanzigen.charsets.registry import read_charset
from hanzigen.config import Config, load_config
from hanzigen.data.dataset import GlyphPairDataset
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.models.factory import load_vqvae
from hanzigen.paths import RunPaths
from hanzigen.training.ldm import perceptual_distance

OUT = Path("outputs/_experiments/stage_a")
DEFAULT_RUNS = ["exp-vq-a", "exp-vq-b", "exp-vq-c"]
FONTS = ("target", "reference")
METRICS = ("lpips", "ssim", "iou", "lost_ink", "extra_ink", "components_differ")
SEED = 2027
BOOTSTRAPS = 10_000


def load_val_set(run: str) -> tuple[GlyphPairDataset, list[int], Config]:
    """The validation pairs of `run`, rendered exactly as in training."""
    paths = RunPaths(run)
    config = load_config(paths.stage("vqvae").record)
    codepoints = read_charset(paths.splits_dir / "val.txt")
    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    data = config.data
    dataset = GlyphPairDataset(
        codepoints,
        GlyphRenderer(target, data.img_size, data.padding, data.vertical_center),
        GlyphRenderer(reference, data.img_size, data.padding),
    )
    return dataset, codepoints, config


def topology(ink: np.ndarray) -> tuple[int, int]:
    """(ink components, holes) of a boolean image; ink is 8-connected."""
    _, components = ndimage.label(ink, structure=np.ones((3, 3)))
    _, background = ndimage.label(~ink)
    return int(components), int(background) - 1


@torch.no_grad()
def restore_and_score(
    model: VQModel,
    images: torch.Tensor,
    codes: int,
    counts: torch.Tensor,
) -> dict[str, list[float]]:
    """Per-image metrics of one batch; also adds the code usage to `counts`."""
    latents = model.encode(images).latents
    quantized, _, (_, _, indices) = model.quantize(latents)
    counts += torch.bincount(indices.flatten().cpu(), minlength=codes)
    restored = model.decode(quantized, force_not_quantize=True).sample.clamp(-1, 1)

    scores: dict[str, list[float]] = {name: [] for name in METRICS}
    ssim = structural_similarity_index_measure(
        restored, images, data_range=2.0, reduction="none"
    )
    scores["ssim"] = cast("torch.Tensor", ssim).tolist()
    for truth, image in zip(images, restored, strict=True):
        # One image at a time, so every glyph has its own score.
        scores["lpips"].append(perceptual_distance(image[None], truth[None]).item())
        ink_truth = (truth[0] < 0).cpu().numpy()
        ink_image = (image[0] < 0).cpu().numpy()
        union = (ink_truth | ink_image).sum()
        scores["iou"].append((ink_truth & ink_image).sum() / union if union else 1.0)
        total = max(ink_truth.sum(), 1)
        scores["lost_ink"].append((ink_truth & ~ink_image).sum() / total)
        scores["extra_ink"].append((ink_image & ~ink_truth).sum() / total)
        scores["components_differ"].append(
            float(topology(ink_truth) != topology(ink_image))
        )
    return scores


def codebook_stats(counts: torch.Tensor) -> dict[str, float]:
    probabilities = counts.double() / counts.sum()
    nonzero = probabilities[probabilities > 0]
    entropy = -(nonzero * nonzero.log()).sum()
    return {
        "codes": len(counts),
        "used": int((counts > 0).sum()),
        "used_fraction": float((counts > 0).sum() / len(counts)),
        "perplexity": float(entropy.exp()),
        "perplexity_fraction": float(entropy.exp() / len(counts)),
        "tokens": int(counts.sum()),
    }


def evaluate(run: str, batch_size: int, device: str) -> dict:
    dataset, codepoints, config = load_val_set(run)
    model = load_vqvae(RunPaths(run).stage("vqvae").model).to(device).eval()
    codes = model.config["num_vq_embeddings"]
    params = sum(p.numel() for p in model.parameters()) / 1e6

    per_font: dict[str, dict[str, list[float]]] = {
        font: {name: [] for name in METRICS} for font in FONTS
    }
    counts = {font: torch.zeros(codes, dtype=torch.long) for font in FONTS}
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=default_collate
    )
    for number, batch in enumerate(loader):
        for font in FONTS:
            scores = restore_and_score(
                model, batch[font].to(device), codes, counts[font]
            )
            for name in METRICS:
                per_font[font][name].extend(scores[name])
        print(f"  {run}: {min((number + 1) * batch_size, len(dataset))}/{len(dataset)}")

    both = torch.stack([counts[font] for font in FONTS]).sum(0)
    return {
        "run": run,
        "params_m": params,
        "latent_channels": model.config["latent_channels"],
        "codes": codes,
        "glyphs": len(codepoints),
        "codepoints": codepoints,
        "per_glyph": per_font,
        "codebook": {
            "target": codebook_stats(counts["target"]),
            "reference": codebook_stats(counts["reference"]),
            "both": codebook_stats(both),
        },
        "config_seed": config.vqvae.seed,
    }


def paired_bootstrap(
    first: Sequence[float], second: Sequence[float]
) -> tuple[float, float, float]:
    """Mean of first - second over the glyphs, and its 95% bootstrap interval."""
    difference = np.asarray(first) - np.asarray(second)
    generator = np.random.default_rng(SEED)
    picks = generator.integers(0, len(difference), (BOOTSTRAPS, len(difference)))
    means = difference[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def write_outputs(results: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    lines = ["# Stage A VQ-VAE evaluation (validation glyphs)", ""]
    for font in FONTS:
        lines += [
            f"## {font} glyphs",
            "",
            (
                "| run | params (M) | LPIPS | SSIM | IoU | lost ink | extra ink | "
                "components differ | codes used | perplexity |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for result in results:
            mean = {name: np.mean(result["per_glyph"][font][name]) for name in METRICS}
            book = result["codebook"][font]
            lines.append(
                f"| {result['run']} | {result['params_m']:.3f} | "
                f"{mean['lpips']:.5f} | {mean['ssim']:.5f} | {mean['iou']:.5f} | "
                f"{mean['lost_ink']:.5f} | {mean['extra_ink']:.5f} | "
                f"{mean['components_differ']:.4f} | "
                f"{book['used']}/{book['codes']} | {book['perplexity']:.1f} |"
            )
        lines.append("")

    lines += [
        "## Paired differences (first - second), target glyphs",
        "",
        "Interval: 95% paired bootstrap over validation glyphs. It covers glyph",
        "sampling only, not training noise.",
        "",
        "| pair | metric | mean difference | 95% interval |",
        "|---|---|---|---|",
    ]
    for index, first in enumerate(results):
        for second in results[index + 1 :]:
            for name in ("lpips", "ssim", "iou"):
                mean, low, high = paired_bootstrap(
                    first["per_glyph"]["target"][name],
                    second["per_glyph"]["target"][name],
                )
                lines.append(
                    f"| {first['run']} - {second['run']} | {name} | "
                    f"{mean:+.5f} | [{low:+.5f}, {high:+.5f}] |"
                )
    lines.append("")

    lines += ["## Worst target glyphs by IoU", ""]
    for result in results:
        iou = np.asarray(result["per_glyph"]["target"]["iou"])
        worst = np.argsort(iou)[:8]
        shown = ", ".join(
            f"{chr(result['codepoints'][i])} ({iou[i]:.3f})" for i in worst
        )
        lines.append(f"- {result['run']}: {shown}")
    lines.append("")
    (OUT / "eval.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {}
    for result in results:
        summary[result["run"]] = {
            "params_m": result["params_m"],
            "latent_channels": result["latent_channels"],
            "codes": result["codes"],
            "glyphs": result["glyphs"],
            "codebook": result["codebook"],
            **{
                font: {
                    name: float(np.mean(result["per_glyph"][font][name]))
                    for name in METRICS
                }
                for font in FONTS
            },
        }
    (OUT / "eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (OUT / "eval_per_glyph.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "font", "codepoint", *METRICS])
        for result in results:
            for font in FONTS:
                for i, codepoint in enumerate(result["codepoints"]):
                    writer.writerow(
                        [
                            result["run"],
                            font,
                            f"U+{codepoint:04X}",
                            *(
                                f"{result['per_glyph'][font][name][i]:.6f}"
                                for name in METRICS
                            ),
                        ]
                    )
    print(f"Wrote {OUT / 'eval.md'}, eval.json and eval_per_glyph.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    results = [evaluate(run, args.batch_size, args.device) for run in args.runs]
    split_files = {tuple(result["codepoints"]) for result in results}
    if len(split_files) != 1:
        sys.exit("the runs were validated on different glyphs; they are not comparable")
    write_outputs(results)


if __name__ == "__main__":
    main()
