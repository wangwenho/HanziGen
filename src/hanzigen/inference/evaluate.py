"""Score the model on the validation glyphs, which it did not learn from.

The drawn glyphs go to `outputs/<name>/evaluate/generated/` and those of the target
font to `target/`. The scores are in `evaluate/metrics.json`: LPIPS, PSNR and SSIM of each
glyph and their mean, and the FID of the drawn glyphs against the real ones.
Running it again redraws them; `run` skips a model that has its scores.

These glyphs also chose the best U-Net during training, so the scores are
slightly optimistic.
"""

from collections.abc import Callable
from statistics import fmean
from typing import cast

import torch
from torch.utils.data import DataLoader, default_collate
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchmetrics.image import (
    FrechetInceptionDistance,
    LearnedPerceptualImagePatchSimilarity,
)
from torchvision.transforms.functional import to_pil_image

from hanzigen import hardware, metrics
from hanzigen.charsets import read_charset
from hanzigen.config import Config
from hanzigen.dataset.pairs import GlyphPairDataset
from hanzigen.files import read_json, write_json, written_whole
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack, open_target
from hanzigen.inference.drawer import load_drawer
from hanzigen.paths import RunPaths
from hanzigen.records import check_model, model_fingerprints
from hanzigen.terminal import Bar, done, say, warn

METRICS = ("lpips", "psnr", "ssim")


def is_current(config: Config) -> bool:
    """Whether the scores are those of this model with these settings."""
    paths = RunPaths(config.name)
    if not paths.metrics_file.is_file():
        return False
    report = read_json(paths.metrics_file)
    wanted = _asked(config, paths)
    return {key: report.get(key) for key in wanted} == wanted


def _asked(config: Config, paths: RunPaths) -> dict[str, object]:
    """What was scored, and how: kept with the scores."""
    settings = config.evaluate.model_dump(mode="json")
    return settings | {"model": model_fingerprints(paths)}


def evaluate(config: Config) -> None:
    check_model(config)
    paths = RunPaths(config.name)
    data = config.data
    options = config.evaluate
    target = GlyphRenderer(open_target(config.font.target), data.img_size, data.padding)
    reference = GlyphRenderer(
        FontStack(config.font.reference), data.img_size, data.padding
    )
    draw = load_drawer(config, options.sample_steps, options.seed)
    lpips = metrics.lpips("none")
    fid = metrics.fid(options.fid_features)

    codepoints = read_charset(paths.split_file("val"))
    dataset = GlyphPairDataset(codepoints, target, reference)
    say(
        "evaluate",
        f"{len(dataset):,} validation glyphs on {hardware.describe(config.hardware)}",
    )
    scores, fid_score = _score(config, paths, dataset, draw, lpips, fid)
    means = {
        metric: fmean(score[metric] for score in scores.values()) for metric in METRICS
    }
    report = _asked(config, paths) | {
        "glyphs": len(scores),
        "scores": {**means, "fid": fid_score},
        "per_glyph": {f"U+{c:04X}": s for c, s in scores.items()},
    }
    say(
        "evaluate",
        f"LPIPS {means['lpips']:.4f}  PSNR {means['psnr']:.2f}  SSIM "
        f"{means['ssim']:.4f}  FID {fid_score:.2f}",
    )
    if len(scores) < options.fid_features:
        warn(
            "evaluate",
            f"FID from fewer glyphs than the {options.fid_features} features: "
            "compare it only on the same glyphs",
        )
    write_json(paths.metrics_file, report)
    done("evaluate", paths.evaluate_dir)


def _score(
    config: Config,
    paths: RunPaths,
    dataset: GlyphPairDataset,
    draw: Callable[[torch.Tensor, list[int]], torch.Tensor],
    lpips: LearnedPerceptualImagePatchSimilarity,
    fid: FrechetInceptionDistance,
) -> tuple[dict[int, dict[str, float]], float]:
    """Draw every glyph of `dataset` into the `generated` folder, save the real
    ones in `target`, and score them: each drawn glyph, and the FID of all."""
    loader = DataLoader(
        dataset,
        batch_size=config.evaluate.batch_size,
        num_workers=config.hardware.num_workers,
        collate_fn=default_collate,
    )
    folders = {kind: paths.evaluate_images(kind) for kind in ("generated", "target")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    scores: dict[int, dict[str, float]] = {}
    with Bar("evaluate", len(dataset), "drawing") as bar:
        for batch in loader:
            codepoints = batch["codepoint"].tolist()
            drawn = draw(batch["reference"], codepoints)
            truth = batch["target"].to(drawn.device)
            values = _metrics(drawn, truth, lpips.to(drawn.device))
            # The FID sums in float64, which Apple GPUs cannot do.
            where = "cpu" if drawn.device.type == "mps" else drawn.device
            fid.to(where)
            fid.update(metrics.unit_rgb(truth).to(where), real=True)
            fid.update(metrics.unit_rgb(drawn).to(where), real=False)
            for i, codepoint in enumerate(codepoints):
                scores[codepoint] = {metric: values[metric][i] for metric in METRICS}
                name = f"U+{codepoint:04X}.png"
                for kind, image in (
                    ("generated", drawn[i]),
                    ("target", batch["target"][i]),
                ):
                    with written_whole(folders[kind] / name) as partial:
                        to_pil_image((image.cpu() + 1) / 2).save(partial, format="PNG")
            bar.advance(len(codepoints))
    fid_score = fid.compute().item()
    return scores, fid_score


def _metrics(
    drawn: torch.Tensor,
    truth: torch.Tensor,
    lpips: LearnedPerceptualImagePatchSimilarity,
) -> dict[str, list[float]]:
    """Every metric of every glyph of a batch (images in [-1, 1]), one call each."""
    per_glyph = lpips(metrics.rgb(drawn), metrics.rgb(truth))
    lpips.reset()  # it adds up what it is given; only this batch is wanted
    psnr = peak_signal_noise_ratio(
        drawn, truth, data_range=2.0, reduction="none", dim=(1, 2, 3)
    )
    ssim = structural_similarity_index_measure(
        drawn, truth, data_range=2.0, reduction="none"
    )
    return {
        "lpips": per_glyph.reshape(-1).tolist(),
        "psnr": psnr.tolist(),
        "ssim": cast("torch.Tensor", ssim).tolist(),
    }
