"""Score the model on the glyphs it was trained and validated with.

For each split of `evaluate.splits` this writes the drawn glyphs to
`outputs/<name>/eval/<split>/gen/` and the real ones to `gt/`. The scores of all
splits are in `eval/metrics.json`: LPIPS, PSNR and SSIM of each glyph and their
mean, and the FID of the drawn glyphs against the real ones. Running it again
redraws them.

The validation glyphs also chose the best U-Net during training, so their scores
are slightly optimistic; the training glyphs were learned from.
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

from hanzigen import metrics
from hanzigen.charsets.registry import read_charset
from hanzigen.config import Config
from hanzigen.dataset.pairs import GlyphPairDataset
from hanzigen.files import write_json, written_whole
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.inference.drawer import load_drawer
from hanzigen.paths import RunPaths
from hanzigen.training.record import check_model

METRICS = ("lpips", "psnr", "ssim")


def evaluate(config: Config) -> None:
    check_model(config)
    paths = RunPaths(config.name)
    data = config.data
    options = config.evaluate
    target = GlyphRenderer(
        FontStack(config.font.target),
        data.img_size,
        data.padding,
        data.vertical_center,
    )
    reference = GlyphRenderer(
        FontStack(config.font.reference), data.img_size, data.padding
    )
    draw = load_drawer(config, options.sample_steps, options.seed)
    lpips = metrics.lpips("none")
    fid = metrics.fid(options.fid_features)

    report: dict[str, object] = options.model_dump(mode="json", exclude={"splits"})
    for split in dict.fromkeys(options.splits):
        codepoints = read_charset(paths.split_file(split))
        dataset = GlyphPairDataset(codepoints, target, reference)
        scores, fid_score = _score(config, paths, dataset, draw, lpips, fid, split)
        means = {
            metric: fmean(score[metric] for score in scores.values())
            for metric in METRICS
        }
        report[split] = {
            "glyphs": len(scores),
            "scores": {**means, "fid": fid_score},
            "per_glyph": {f"U+{c:04X}": s for c, s in scores.items()},
        }
        print(
            f"{split}: {len(scores):,} glyphs, LPIPS {means['lpips']:.4f}, PSNR "
            f"{means['psnr']:.2f}, SSIM {means['ssim']:.4f}, FID {fid_score:.2f}"
        )
        if len(scores) < options.fid_features:
            print(
                f"  The FID of {split} comes from fewer glyphs than the "
                f"{options.fid_features} features: compare it only with FIDs of "
                "the same glyphs, or lower evaluate.fid_features."
            )
    write_json(paths.metrics_file, report)
    print(f"Results in {paths.eval_dir}")


def _score(
    config: Config,
    paths: RunPaths,
    dataset: GlyphPairDataset,
    draw: Callable[[torch.Tensor, list[int]], torch.Tensor],
    lpips: LearnedPerceptualImagePatchSimilarity,
    fid: FrechetInceptionDistance,
    split: str,
) -> tuple[dict[int, dict[str, float]], float]:
    """Draw every glyph of `dataset` into the `gen` folder of `split`, save the
    real ones in `gt`, and score them: each drawn glyph, and the FID of all."""
    loader = DataLoader(
        dataset,
        batch_size=config.evaluate.batch_size,
        num_workers=config.hardware.num_workers,
        collate_fn=default_collate,
    )
    folders = {kind: paths.eval_images(split, kind) for kind in ("gen", "gt")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    scores: dict[int, dict[str, float]] = {}
    for batch in loader:
        codepoints = batch["codepoint"].tolist()
        drawn = draw(batch["reference"], codepoints)
        truth = batch["target"].to(drawn.device)
        values = _metrics(drawn, truth, lpips.to(drawn.device))
        fid.to(drawn.device)
        fid.update(metrics.unit_rgb(truth), real=True)
        fid.update(metrics.unit_rgb(drawn), real=False)
        for i, codepoint in enumerate(codepoints):
            scores[codepoint] = {metric: values[metric][i] for metric in METRICS}
            name = f"U+{codepoint:04X}.png"
            for kind, image in (("gen", drawn[i]), ("gt", batch["target"][i])):
                with written_whole(folders[kind] / name) as partial:
                    to_pil_image((image.cpu() + 1) / 2).save(partial, format="PNG")
        print(f"{split} {len(scores):,}/{len(dataset):,}", flush=True)
    fid_score = fid.compute().item()
    fid.reset()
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
