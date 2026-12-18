"""Evaluate the best stage B U-Nets on every validation glyph.

    uv run python configs/experiments/stage_b/evaluate.py
    uv run python configs/experiments/stage_b/evaluate.py exp-unet-s exp-unet-m
    uv run python configs/experiments/stage_b/evaluate.py --report-only
    uv run python configs/experiments/stage_b/evaluate.py exp-d-g8-s2027 exp-d-g8-s2027@0.999

A run name may end in `@<decay>` (for example `exp-d-g8-s2027@0.999`): the moving
average of the U-Net weights saved as `ldm/model_ema<decay>` is evaluated instead of
the raw best model, with the same VQ-VAE and the same glyphs.

Run it from the repository root. For every run it loads the best model in
`outputs/<run>/ldm/model` (best `val/lpips` on the 64 training-time validation
glyphs), draws the target glyph of every glyph in `outputs/<run>/splits/val.txt`
from the reference glyph (50-step DDIM, as in training, in fp32) and measures:

* PSNR (`data_range=2`, images are in [-1, 1]), SSIM and LPIPS
  (`hanzigen.training.ldm.perceptual_distance`, the function behind `val/lpips`);
* IoU of the ink after thresholding both images at 0 (ink is below 0);
* the VQ-VAE restoration floor: the same metrics for the target glyph restored by
  the VQ-VAE alone (encode, quantize, decode). A generated glyph cannot be better
  than this in expectation, so it separates VQ-VAE error from U-Net error;
* simplified topology and background-dirt metrics, written here with scipy only
  (the definitions follow the idea of ../HanziGen2/models/glyph_metrics.py, but no
  code is shared): ink specks and pinholes smaller than 4 pixels are removed from
  both images first, then the number of ink components (8-connected) and holes
  (4-connected background regions that do not touch the border) are compared, and
  the "dirt" is measured on the background farther than 8 pixels from the target
  ink.

Two groups of glyphs are reported besides all of them. `tuned` is the first 64
glyphs of val.txt: training chose the best epoch on them (`val/lpips`), so they are
slightly flattered. `held_out` is the rest, which no training decision has seen.
Run-to-run noise from the DDIM starting noise is shown separately (`--seeds`).

Results go to `outputs/_experiments/stage_b/` as `eval.md` (tables), `eval.json`
(aggregates) and `eval_per_glyph.csv` (one row per run, seed and glyph, for paired
comparisons). The paired bootstrap interval only reflects which validation glyphs
were drawn. It is NOT the training noise of a configuration: that needs extra
training seeds (docs/v2_model_exp.md, section 5.5).
"""

import argparse
import csv
import hashlib
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import torch
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from scipy import ndimage
from torch.utils.data import DataLoader, default_collate
from torchmetrics.functional.image import (
    learned_perceptual_image_patch_similarity,
    structural_similarity_index_measure,
)

from hanzigen.charsets.registry import read_charset
from hanzigen.config import load_config
from hanzigen.data.dataset import GlyphPairDataset
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.models import latent
from hanzigen.models.diffusion import sample
from hanzigen.models.factory import load_vqvae
from hanzigen.paths import RunPaths
from hanzigen.training.ldm import SAMPLE_STEPS, perceptual_distance
from hanzigen.training.run import EVAL_GLYPHS

OUT = Path("outputs/_experiments/stage_b")
DEFAULT_RUNS = ["exp-unet-l", "exp-unet-m", "exp-unet-s", "exp-unet-xs"]
FLOOR = "vq-floor"
IMAGE_METRICS = ("psnr", "ssim", "lpips", "iou")
TOPOLOGY_METRICS = (
    "components_error",
    "holes_error",
    "components_diff",
    "holes_diff",
    "topology_match",
)
DIRT_METRICS = ("bg_noise", "bg_speckle", "stray_blobs")
METRICS = IMAGE_METRICS + TOPOLOGY_METRICS + DIRT_METRICS
HIGHER_IS_BETTER = {"psnr", "ssim", "iou", "topology_match"}
CLEAN_PIXELS = 4  # specks and pinholes smaller than this are ignored
FAR_PIXELS = 8  # "background" means farther than this from the target ink
SPECKLE_DARKNESS = 0.1  # a background pixel this dark counts as a speckle
SEED = 2027
BOOTSTRAPS = 10_000
CSV_NAME = "eval_per_glyph.csv"


# --- simplified topology and dirt metrics (scipy only) ---------------------------


def split_spec(spec: str) -> tuple[str, str | None]:
    """`run` or `run@decay` into the run name and the decay (None: raw weights)."""
    run, _, decay = spec.partition("@")
    return run, decay or None


def model_folder(spec: str) -> Path:
    """The saved model of a run name, or of its moving average."""
    run, decay = split_spec(spec)
    stage = RunPaths(run).stage("ldm")
    return stage.ema_model(float(decay)) if decay else stage.model


def clean(ink: np.ndarray, min_pixels: int = CLEAN_PIXELS) -> np.ndarray:
    """Remove ink specks and fill pinholes smaller than `min_pixels` pixels."""
    labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
    if count:
        small = np.bincount(labels.ravel()) < min_pixels
        small[0] = False
        ink = ink & ~small[labels]
    background, count = ndimage.label(~ink)  # 4-connected
    if count:
        small = np.bincount(background.ravel(), minlength=count + 1) < min_pixels
        small[0] = False
        border = np.unique(
            np.concatenate(
                [background[0], background[-1], background[:, 0], background[:, -1]]
            )
        )
        small[border] = False  # a region on the border is not a hole
        ink = ink | small[background]
    return ink


def topology(ink: np.ndarray) -> tuple[int, int]:
    """(ink components, holes) of a boolean image; ink is 8-connected."""
    _, components = ndimage.label(ink, structure=np.ones((3, 3)))
    background, count = ndimage.label(~ink)
    border = set(
        np.unique(
            np.concatenate(
                [background[0], background[-1], background[:, 0], background[:, -1]]
            )
        ).tolist()
    )
    border.discard(0)
    return int(components), int(count - len(border))


def lpips_per_glyph(images: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """What `perceptual_distance` computes, but one value per image. The library
    function rebuilds the network on every call and only returns the batch mean;
    `check_lpips` confirms that both agree."""
    return learned_perceptual_image_patch_similarity(
        images.clamp(-1, 1).repeat(1, 3, 1, 1),
        truth.repeat(1, 3, 1, 1),
        net_type="alex",
        reduction="none",
    )


def check_lpips(device: str) -> None:
    generator = torch.Generator().manual_seed(0)
    a = (torch.rand(2, 1, 128, 128, generator=generator) * 2 - 1).to(device)
    b = (torch.rand(2, 1, 128, 128, generator=generator) * 2 - 1).to(device)
    ours = lpips_per_glyph(a, b).mean().item()
    theirs = perceptual_distance(a, b).item()
    if abs(ours - theirs) > 1e-5:
        raise SystemExit(
            f"per-glyph LPIPS {ours} differs from perceptual_distance {theirs}"
        )


def glyph_scores(
    image: torch.Tensor, truth: torch.Tensor, lpips: float
) -> dict[str, float]:
    """All per-glyph metrics of one image against its truth, both [1, H, W] in
    [-1, 1] on the same device; `lpips` comes from `lpips_per_glyph`."""
    image = image.clamp(-1, 1)
    mse = (image - truth).square().mean().item()
    scores = {
        "psnr": 10 * math.log10(4.0 / max(mse, 1e-12)),
        "ssim": cast(
            "torch.Tensor",
            structural_similarity_index_measure(
                image[None], truth[None], data_range=2.0
            ),
        ).item(),
        "lpips": lpips,
    }

    raw_ink = (image[0] < 0).cpu().numpy()
    truth_ink = (truth[0] < 0).cpu().numpy()
    union = (raw_ink | truth_ink).sum()
    scores["iou"] = float((raw_ink & truth_ink).sum() / union) if union else 1.0

    components, holes = topology(clean(raw_ink))
    want_components, want_holes = topology(clean(truth_ink))
    scores["components_error"] = float(abs(components - want_components))
    scores["holes_error"] = float(abs(holes - want_holes))
    scores["components_diff"] = float(components - want_components)
    scores["holes_diff"] = float(holes - want_holes)
    scores["topology_match"] = float(
        components == want_components and holes == want_holes
    )

    # Dirt: ink-like pixels far from where the glyph has ink.
    far = ndimage.distance_transform_edt(~truth_ink) > FAR_PIXELS
    darkness = ((1 - image[0]) / 2).cpu().numpy()[far] if far.any() else np.zeros(1)
    scores["bg_noise"] = float(darkness.mean())
    scores["bg_speckle"] = float((darkness > SPECKLE_DARKNESS).mean())
    labels, count = ndimage.label(raw_ink, structure=np.ones((3, 3)))
    near = set(np.unique(labels[~far]).tolist()) - {0}
    scores["stray_blobs"] = float(count - len(near))
    return scores


# --- generation ------------------------------------------------------------------


def load_val_set(run: str) -> tuple[GlyphPairDataset, list[int]]:
    """The validation pairs of `run`, rendered exactly as in training."""
    paths = RunPaths(split_spec(run)[0])
    config = load_config(paths.stage("ldm").record)
    codepoints = read_charset(paths.splits_dir / "val.txt")
    data = config.data
    dataset = GlyphPairDataset(
        codepoints,
        GlyphRenderer(
            FontStack(config.font.target),
            data.img_size,
            data.padding,
            data.vertical_center,
        ),
        GlyphRenderer(FontStack(config.font.reference), data.img_size, data.padding),
    )
    return dataset, codepoints


def fingerprint(directory: Path) -> str:
    """A short hash of every file in a model folder."""
    digest = hashlib.sha256()
    for file in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(file.relative_to(directory).as_posix().encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()[:12]


def loader_for(dataset: GlyphPairDataset, batch_size: int, limit: int | None):
    data = torch.utils.data.Subset(dataset, range(limit)) if limit else dataset
    return DataLoader(
        data, batch_size=batch_size, shuffle=False, collate_fn=default_collate
    )


@torch.no_grad()
def evaluate_floor(
    run: str, batch_size: int, device: str, limit: int | None
) -> list[dict]:
    """The target glyphs restored by the VQ-VAE alone."""
    dataset, _codepoints = load_val_set(run)
    vqvae = load_vqvae(RunPaths(split_spec(run)[0]).stage("vqvae").model)
    vqvae = vqvae.to(device).eval()
    rows = []
    for batch in loader_for(dataset, batch_size, limit):
        target = batch["target"].to(device)
        restored = latent.decode(vqvae, latent.encode(vqvae, target))
        distances = lpips_per_glyph(restored, target).tolist()
        for codepoint, image, truth, distance in zip(
            batch["codepoint"].tolist(), restored, target, distances, strict=True
        ):
            rows.append(
                {"run": FLOOR, "seed": 0, "codepoint": codepoint}
                | glyph_scores(image, truth, distance)
            )
    return rows


@torch.no_grad()
def evaluate_run(
    run: str, seeds: Sequence[int], batch_size: int, device: str, limit: int | None
) -> list[dict]:
    paths = RunPaths(split_spec(run)[0])
    model_dir = model_folder(run)
    dataset, _codepoints = load_val_set(run)
    vqvae = load_vqvae(paths.stage("vqvae").model).to(device).eval()
    unet = UNet2DModel.from_pretrained(model_dir / "unet").to(device).eval()
    scheduler = cast(
        "DDIMScheduler", DDIMScheduler.from_pretrained(model_dir / "scheduler")
    )
    stats = json.loads((model_dir / "latent.json").read_text(encoding="utf-8"))
    shift, scale = stats["shift"], stats["scale"]

    rows = []
    for seed in seeds:
        done = 0
        for batch in loader_for(dataset, batch_size, limit):
            reference = batch["reference"].to(device)
            target = batch["target"].to(device)
            codes = batch["codepoint"].tolist()
            start = (latent.encode(vqvae, reference) - shift) * scale
            drawn = sample(unet, scheduler, start, codes, steps=SAMPLE_STEPS, seed=seed)
            generated = latent.decode(vqvae, drawn / scale + shift)
            distances = lpips_per_glyph(generated, target).tolist()
            for codepoint, image, truth, distance in zip(
                codes, generated, target, distances, strict=True
            ):
                rows.append(
                    {"run": run, "seed": seed, "codepoint": codepoint}
                    | glyph_scores(image, truth, distance)
                )
            done += len(codes)
            print(f"  {run} seed {seed}: {done}/{limit or len(dataset)}", flush=True)
    return rows


def count_parameters(run: str) -> float:
    unet = UNet2DModel.from_pretrained(model_folder(run) / "unet")
    return sum(p.numel() for p in unet.parameters()) / 1e6


# --- statistics ------------------------------------------------------------------


def paired_bootstrap(
    first: Sequence[float] | np.ndarray, second: Sequence[float] | np.ndarray
) -> tuple[float, float, float]:
    """Mean of first - second over the glyphs, and its 95% bootstrap interval."""
    difference = np.asarray(first) - np.asarray(second)
    generator = np.random.default_rng(SEED)
    picks = generator.integers(0, len(difference), (BOOTSTRAPS, len(difference)))
    low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def mean_interval(values: Sequence[float]) -> tuple[float, float, float]:
    array = np.asarray(values)
    generator = np.random.default_rng(SEED)
    picks = generator.integers(0, len(array), (BOOTSTRAPS, len(array)))
    low, high = np.percentile(array[picks].mean(axis=1), [2.5, 97.5])
    return float(array.mean()), float(low), float(high)


# --- report ----------------------------------------------------------------------


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = []
        for raw in csv.DictReader(file):
            row = {"run": raw["run"], "seed": int(raw["seed"])}
            row["codepoint"] = int(raw["codepoint"].removeprefix("U+"), 16)
            row |= {name: float(raw[name]) for name in METRICS}
            rows.append(row)
    return rows


def write_rows(path: Path, rows: list[dict], tuned: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "seed", "codepoint", "group", *METRICS])
        for row in rows:
            group = "tuned" if row["codepoint"] in tuned else "held_out"
            writer.writerow(
                [
                    row["run"],
                    row["seed"],
                    f"U+{row['codepoint']:04X}",
                    group,
                    *(f"{row[name]:.6f}" for name in METRICS),
                ]
            )


def logged_validation(run: str) -> tuple[float, int] | None:
    """Best `val/lpips` and its epoch from MLflow, if it can be read."""
    try:
        import mlflow

        client = mlflow.tracking.MlflowClient("sqlite:///mlruns.db")
        experiment = client.get_experiment_by_name("hanzigen")
        assert experiment is not None
        found = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.mlflow.runName = '{split_spec(run)[0]}-ldm'",
        )
        decay = split_spec(run)[1]
        metric = f"val/lpips_ema{decay}" if decay else "val/lpips"
        history = client.get_metric_history(found[0].info.run_id, metric)
        best = min(history, key=lambda m: m.value)
        steps = client.get_metric_history(found[0].info.run_id, "epoch")
        epoch = min(steps, key=lambda m: abs(m.step - best.step)).value
        return best.value, round(epoch) + 1
    except Exception as error:  # noqa: BLE001  the report must not depend on MLflow
        print(f"  could not read MLflow for {run}: {error}")
        return None


def table(rows: list[dict], codepoints: Sequence[int] | None, seed: int, order: list):
    """Per-run mean of every metric over `codepoints` (all glyphs if None)."""
    chosen = None if codepoints is None else set(codepoints)
    out = {}
    for run in order:
        picked = [
            row
            for row in rows
            if row["run"] == run
            and row["seed"] == seed
            and (chosen is None or row["codepoint"] in chosen)
        ]
        out[run] = {name: [row[name] for row in picked] for name in METRICS}
        out[run]["codepoint"] = [row["codepoint"] for row in picked]
    return out


def fmt(name: str, value: float) -> str:
    if name in ("ssim", "iou"):
        return f"{value:.5f}"
    if name == "lpips":
        return f"{value:.4f}"
    if name == "psnr":
        return f"{value:.2f}"
    return f"{value:.4f}"


def write_report(rows: list[dict], runs: list[str], codepoints: list[int]) -> None:
    tuned = codepoints[:EVAL_GLYPHS]
    held_out = codepoints[EVAL_GLYPHS:]
    order = [*runs, FLOOR]
    seeds = sorted({row["seed"] for row in rows if row["run"] in runs})
    params = {run: count_parameters(run) for run in runs}
    groups = {
        "all": (codepoints, "all validation glyphs"),
        "held_out": (held_out, "held-out glyphs (not used to pick the best epoch)"),
        "tuned": (tuned, "the 64 glyphs used to pick the best epoch"),
    }

    lines = [
        "# Stage B LDM evaluation (validation glyphs, seed 0 draws)",
        "",
        (
            f"{len(codepoints)} validation glyphs: {len(held_out)} held out, "
            f"{len(tuned)} tuned (first {EVAL_GLYPHS} of val.txt)."
        ),
        "Drawn in fp32 with 50-step DDIM and noise seed 0, as in training.",
        "`vq-floor` is the target glyph restored by the VQ-VAE alone.",
        "",
        "## Check against the training log",
        "",
        (
            "Mean LPIPS of the 64 tuned glyphs recomputed here (fp32, per-glyph "
            "LPIPS averaged) against the best `val/lpips` in MLflow (bf16 autocast "
            "may apply during training)."
        ),
        "",
        "| run | params (M) | MLflow best val/lpips (epoch) | recomputed, tuned 64 |",
        "|---|---|---|---|",
    ]
    tuned_table = table(rows, tuned, 0, runs)
    for run in runs:
        logged = logged_validation(run)
        shown = f"{logged[0]:.5f} ({logged[1]})" if logged else "n/a"
        lines.append(
            f"| {run} | {params[run]:.2f} | {shown} | "
            f"{np.mean(tuned_table[run]['lpips']):.5f} |"
        )
    lines.append("")

    summary: dict = {"params_m": params, "groups": {}}
    for key, (members, title) in groups.items():
        data = table(rows, members, 0, order)
        lines += [
            f"## Image metrics, {title} (n = {len(members)})",
            "",
            "| run | params (M) | PSNR | SSIM | LPIPS (95% interval) | IoU |",
            "|---|---|---|---|---|---|",
        ]
        summary["groups"][key] = {}
        for run in order:
            mean, low, high = mean_interval(data[run]["lpips"])
            means = {name: float(np.mean(data[run][name])) for name in METRICS}
            summary["groups"][key][run] = means
            size = f"{params[run]:.2f}" if run in params else "-"
            lines.append(
                f"| {run} | {size} | {fmt('psnr', means['psnr'])} | "
                f"{fmt('ssim', means['ssim'])} | {mean:.4f} "
                f"[{low:.4f}, {high:.4f}] | {fmt('iou', means['iou'])} |"
            )
        lines.append("")

    data = table(rows, codepoints, 0, order)
    lines += [
        "## Topology and background dirt (all glyphs)",
        "",
        (
            f"Specks and pinholes under {CLEAN_PIXELS} px are removed from both images "
            f"first. Components: 8-connected ink. Holes: 4-connected background "
            f"regions off the border. `diff` is generated minus target "
            f"(positive components = broken or extra strokes, negative = glued). "
            f"Dirt is measured farther than {FAR_PIXELS} px from the target ink: "
            f"`bg noise` is the mean ink level, `speckle` the share of pixels above "
            f"{SPECKLE_DARKNESS}, `stray` the mean number of raw ink blobs lying "
            f"entirely in that background."
        ),
        "",
        (
            "| run | components error | holes error | diff comp. | diff holes | "
            "topology match | bg noise | speckle | stray blobs | glyphs with stray |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in order:
        item = data[run]
        stray = np.asarray(item["stray_blobs"])
        lines.append(
            f"| {run} | {np.mean(item['components_error']):.4f} | "
            f"{np.mean(item['holes_error']):.4f} | "
            f"{np.mean(item['components_diff']):+.4f} | "
            f"{np.mean(item['holes_diff']):+.4f} | "
            f"{np.mean(item['topology_match']):.4f} | "
            f"{np.mean(item['bg_noise']):.5f} | {np.mean(item['bg_speckle']):.5f} | "
            f"{stray.mean():.4f} | {(stray > 0).mean():.4f} |"
        )
    lines.append("")

    for key in ("all", "held_out"):
        members = groups[key][0]
        data = table(rows, members, 0, runs)
        lines += [
            f"## Paired differences (first - second), {groups[key][1]}",
            "",
            (
                "Interval: 95% paired bootstrap over validation glyphs. It covers glyph "
                "sampling only, not training noise. A + sign is better for PSNR, SSIM, "
                "IoU and topology match; a - sign is better for the others."
            ),
            "",
            "| pair | metric | mean difference | 95% interval |",
            "|---|---|---|---|",
        ]
        for index, first in enumerate(runs):
            for second in runs[index + 1 :]:
                for name in (
                    "lpips",
                    "psnr",
                    "ssim",
                    "iou",
                    "components_error",
                    "holes_error",
                    "topology_match",
                ):
                    mean, low, high = paired_bootstrap(
                        data[first][name], data[second][name]
                    )
                    lines.append(
                        f"| {first} - {second} | {name} | {mean:+.5f} | "
                        f"[{low:+.5f}, {high:+.5f}] |"
                    )
        lines.append("")

    if len(seeds) > 1:
        lines += [
            "## DDIM noise-seed spread (all glyphs, same trained model)",
            "",
            (
                "Only the starting noise of the sampler changes. This is smaller than, "
                "and different from, the noise between training seeds."
            ),
            "",
            "| run | " + " | ".join(f"LPIPS seed {s}" for s in seeds) + " | std |",
            "|---|" + "---|" * (len(seeds) + 1),
        ]
        summary["sampler_seed_lpips"] = {}
        for run in runs:
            means = [
                float(np.mean(table(rows, codepoints, s, [run])[run]["lpips"]))
                for s in seeds
            ]
            summary["sampler_seed_lpips"][run] = means
            lines.append(
                f"| {run} | "
                + " | ".join(f"{m:.5f}" for m in means)
                + f" | {np.std(means, ddof=1):.5f} |"
            )
        lines.append("")
        # Seed-averaged LPIPS per glyph, for a less noisy comparison.
        lines += [
            "Mean over seeds of the per-glyph LPIPS, paired differences (all glyphs):",
            "",
            "| pair | mean difference | 95% interval |",
            "|---|---|---|",
        ]
        averaged = {
            run: np.mean(
                [table(rows, codepoints, s, [run])[run]["lpips"] for s in seeds],
                axis=0,
            )
            for run in runs
        }
        for index, first in enumerate(runs):
            for second in runs[index + 1 :]:
                mean, low, high = paired_bootstrap(averaged[first], averaged[second])
                lines.append(
                    f"| {first} - {second} | {mean:+.5f} | [{low:+.5f}, {high:+.5f}] |"
                )
        lines.append("")

    lines += ["## Worst glyphs by LPIPS (seed 0)", ""]
    data = table(rows, codepoints, 0, runs)
    for run in runs:
        lpips = np.asarray(data[run]["lpips"])
        worst = np.argsort(lpips)[::-1][:8]
        shown = ", ".join(
            f"{chr(data[run]['codepoint'][i])} ({lpips[i]:.3f})" for i in worst
        )
        lines.append(f"- {run}: {shown}")
    lines.append("")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {OUT / 'eval.md'}, eval.json and {CSV_NAME}")


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--seeds", type=int, default=3, help="DDIM noise seeds 0..N-1 (default 3)"
    )
    parser.add_argument(
        "--limit", type=int, help="only the first N glyphs (smoke test)"
    )
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    OUT = args.out
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    codepoints = read_charset(
        RunPaths(split_spec(args.runs[0])[0]).splits_dir / "val.txt"
    )
    if args.limit:
        codepoints = codepoints[: args.limit]
    csv_path = OUT / CSV_NAME

    if not args.report_only:
        # The runs must share the split and the VQ-VAE, or they are not comparable.
        for run in args.runs:
            same = read_charset(RunPaths(split_spec(run)[0]).splits_dir / "val.txt")
            if same[: len(codepoints)] != codepoints:
                raise SystemExit(f"{run} was validated on different glyphs")
        check_lpips(args.device)
        prints = {
            run: fingerprint(RunPaths(split_spec(run)[0]).stage("vqvae").model)
            for run in args.runs
        }
        print("VQ-VAE fingerprints:", prints)
        if len(set(prints.values())) != 1:
            raise SystemExit("the runs use different VQ-VAEs")

        rows = evaluate_floor(args.runs[0], args.batch_size, args.device, args.limit)
        for run in args.runs:
            rows += evaluate_run(
                run, range(args.seeds), args.batch_size, args.device, args.limit
            )
        write_rows(csv_path, rows, set(codepoints[:EVAL_GLYPHS]))

    rows = read_rows(csv_path)
    write_report(rows, args.runs, codepoints)


if __name__ == "__main__":
    main()
