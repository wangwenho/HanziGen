"""Splits and glyph pairs."""

import pytest
from conftest import MakeFont
from torch.utils.data import DataLoader

from hanzigen.dataset.pairs import GlyphPairDataset
from hanzigen.dataset.split import split_codepoints
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack

BOX = (100, 0, 900, 800)
SHE, SHE_COMPAT = 0x793E, 0xFA4C


def test_split_is_reproducible_and_complete() -> None:
    codepoints = list(range(0x4E00, 0x4E00 + 100))

    train, val = split_codepoints(codepoints, (0.8, 0.2), seed=1)

    assert (len(train), len(val)) == (80, 20)
    assert sorted(train + val) == codepoints
    assert split_codepoints(codepoints, (0.8, 0.2), seed=1) == (train, val)
    assert split_codepoints(codepoints, (0.8, 0.2), seed=2) != (train, val)


@pytest.mark.parametrize("seed", range(20))
def test_compatibility_twins_stay_together(seed: int) -> None:
    codepoints = [SHE, SHE_COMPAT, *range(0x4E00, 0x4E00 + 8)]

    train, val = split_codepoints(codepoints, (0.5, 0.5), seed)

    assert {SHE, SHE_COMPAT} <= set(train) or {SHE, SHE_COMPAT} <= set(val)


def test_split_needs_enough_characters() -> None:
    with pytest.raises(ValueError, match="one side is empty"):
        split_codepoints([0x4E00], (0.8, 0.2), seed=1)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_dataset(make_font: MakeFont, num_workers: int) -> None:
    target = make_font({SHE: BOX, SHE_COMPAT: BOX}, name="target")
    # The reference lacks the compatibility ideograph and uses its twin.
    reference = make_font({SHE: BOX}, name="reference")
    dataset = GlyphPairDataset(
        [SHE, SHE_COMPAT],
        GlyphRenderer(FontStack(target), image_size=64, padding=0.1),
        GlyphRenderer(FontStack(reference), image_size=64, padding=0.1),
    )
    dataset[0]  # open the fonts in this process before workers start

    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=num_workers)))

    assert batch["target"].shape == (2, 1, 64, 64)
    assert batch["codepoint"].tolist() == [SHE, SHE_COMPAT]
    # White background, black ink.
    assert batch["target"][0, 0, 0, 0] == 1
    assert batch["reference"][1, 0, 32, 32] == -1
