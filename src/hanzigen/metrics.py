"""The image metrics, defined once for training and `evaluate`."""

from typing import Literal

import torch
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity


def lpips(
    reduction: Literal["mean", "none"] = "mean",
) -> LearnedPerceptualImagePatchSimilarity:
    """LPIPS (lower is better) of images in [-1, 1]; see `rgb`. Build it once: the
    network behind it is loaded when it is made."""
    return LearnedPerceptualImagePatchSimilarity(net_type="alex", reduction=reduction)


def rgb(images: torch.Tensor) -> torch.Tensor:
    """Grey images as the three channels LPIPS expects."""
    return images.repeat(1, 3, 1, 1)
