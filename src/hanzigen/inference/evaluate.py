"""Score the model on the glyphs it was trained and validated with.

For each split of `evaluate.splits` this writes `outputs/<name>/eval/<split>/`:
the drawn glyphs in `gen/`, the real ones in `gt/`, and `worst.png` (reference,
target and drawn glyph of the highest LPIPS). The scores of all splits are in
`eval/metrics.json`. Running it again redraws them.

The validation glyphs also chose the best U-Net during training, so their scores
are slightly optimistic; the training glyphs were learned from.
"""

import json
from collections.abc import Callable
from pathlib import Path
from statistics import fmean
from typing import cast

import torch
from torch.utils.data import DataLoader, default_collate
from torchmetrics.functional.image import (
    learned_perceptual_image_patch_similarity,
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import save_image

from hanzigen.charsets.registry import read_charset
from hanzigen.config import Config
from hanzigen.data.dataset import GlyphPairDataset
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.inference.generate import check_model, load_drawer
from hanzigen.paths import RunPaths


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

    report: dict[str, object] = options.model_dump(mode="json", exclude={"splits"})
    for split in dict.fromkeys(options.splits):
        codepoints = read_charset(paths.splits_dir / f"{split}.txt")
        dataset = GlyphPairDataset(codepoints, target, reference)
        scores = _score(config, dataset, draw, paths.eval_dir / split, split)
        means = {
            metric: fmean(score[metric] for score in scores.values())
            for metric in ("lpips", "psnr", "ssim")
        }
        report[split] = {
            "glyphs": len(scores),
            "mean": means,
            "per_glyph": {f"U+{c:04X}": s for c, s in scores.items()},
        }
        print(
            f"{split}: {len(scores):,} glyphs, LPIPS {means['lpips']:.4f} (lower "
            f"is better), PSNR {means['psnr']:.2f}, SSIM {means['ssim']:.4f}"
        )
    (paths.eval_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Results in {paths.eval_dir}")


def _score(
    config: Config,
    dataset: GlyphPairDataset,
    draw: Callable[[torch.Tensor, list[int]], torch.Tensor],
    output: Path,
    split: str,
) -> dict[int, dict[str, float]]:
    """Draw every glyph of `dataset` into `output` and score it."""
    loader = DataLoader(
        dataset,
        batch_size=config.evaluate.batch_size,
        num_workers=config.ldm.num_workers,
        collate_fn=default_collate,
    )
    for folder in ("gen", "gt"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    scores: dict[int, dict[str, float]] = {}
    images: dict[int, torch.Tensor] = {}
    for batch in loader:
        codepoints = batch["codepoint"].tolist()
        drawn = draw(batch["reference"], codepoints)
        truth = batch["target"].to(drawn.device)
        lpips = learned_perceptual_image_patch_similarity(
            drawn.repeat(1, 3, 1, 1), truth.repeat(1, 3, 1, 1), reduction="none"
        ).reshape(-1)
        for i, codepoint in enumerate(codepoints):
            one, real = drawn[i : i + 1], truth[i : i + 1]
            scores[codepoint] = {
                "lpips": lpips[i].item(),
                "psnr": peak_signal_noise_ratio(one, real, data_range=2.0).item(),
                "ssim": cast(
                    "torch.Tensor",
                    structural_similarity_index_measure(one, real, data_range=2.0),
                ).item(),
            }
            name = f"U+{codepoint:04X}.png"
            to_pil_image((drawn[i].cpu() + 1) / 2).save(output / "gen" / name)
            to_pil_image((batch["target"][i] + 1) / 2).save(output / "gt" / name)
            images[codepoint] = torch.stack(
                [batch["reference"][i], batch["target"][i], drawn[i].cpu()]
            )
        print(f"{split} {len(scores):,}/{len(dataset):,}", flush=True)
        worst = sorted(scores, key=lambda c: -scores[c]["lpips"])
        images = {c: images[c] for c in worst[: config.evaluate.worst]}
    rows = torch.cat(list(images.values()))
    save_image((rows + 1) / 2, output / "worst.png", nrow=3)
    return scores
