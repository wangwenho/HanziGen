"""The image metrics, defined once for training and `evaluate`."""

from typing import Literal

import torch
from torchmetrics.image import (
    FrechetInceptionDistance,
    LearnedPerceptualImagePatchSimilarity,
)


def lpips(
    reduction: Literal["mean", "none"] = "mean",
) -> LearnedPerceptualImagePatchSimilarity:
    """LPIPS (lower is better) of images in [-1, 1]; see `rgb`. Build it once: the
    network behind it is loaded when it is made."""
    return LearnedPerceptualImagePatchSimilarity(net_type="alex", reduction=reduction)


def rgb(images: torch.Tensor) -> torch.Tensor:
    """Grey images as the three channels LPIPS expects."""
    return images.repeat(1, 3, 1, 1)


def fid(features: int) -> FrechetInceptionDistance:
    """FID (lower is better) of images in [0, 1]; see `unit_rgb`. It compares two
    sets of images, not single ones. `features` is the size of the Inception
    features: 2048 is the usual FID, smaller ones suit fewer images."""
    return FrechetInceptionDistance(feature=features, normalize=True)


def unit_rgb(images: torch.Tensor) -> torch.Tensor:
    """Grey images in [-1, 1] as RGB images in [0, 1]."""
    return rgb((images.clamp(-1, 1) + 1) / 2)
