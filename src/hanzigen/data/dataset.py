"""Paired glyph images, rendered on the fly."""

from typing import TypedDict

import torch
from torch.utils.data import Dataset

from hanzigen.fonts.coverage import reference_codepoint
from hanzigen.fonts.render import GlyphRenderer


class GlyphPair(TypedDict):
    target: torch.Tensor
    reference: torch.Tensor
    codepoint: int


class GlyphBatch(TypedDict):
    """What a DataLoader makes out of several `GlyphPair`s."""

    target: torch.Tensor
    reference: torch.Tensor
    codepoint: torch.Tensor


def render_tensor(renderer: GlyphRenderer, codepoint: int) -> torch.Tensor:
    """A [1, H, W] image in [-1, 1]: white background (1), black ink (-1)."""
    coverage = renderer.render(codepoint)
    if coverage is None:
        raise ValueError(f"no glyph for U+{codepoint:04X} in {renderer.fonts.paths}")
    return torch.from_numpy(1 - 2 * coverage).unsqueeze(0)


class GlyphPairDataset(Dataset[GlyphPair]):
    def __init__(
        self, codepoints: list[int], target: GlyphRenderer, reference: GlyphRenderer
    ) -> None:
        self.codepoints = codepoints
        self.target = target
        self.reference = reference

    def __len__(self) -> int:
        return len(self.codepoints)

    def __getitem__(self, index: int) -> GlyphPair:
        codepoint = self.codepoints[index]
        source = reference_codepoint(self.reference.fonts, codepoint)
        if source is None:
            raise ValueError(f"the reference font cannot draw U+{codepoint:04X}")
        return {
            "target": render_tensor(self.target, codepoint),
            "reference": render_tensor(self.reference, source),
            "codepoint": codepoint,
        }
