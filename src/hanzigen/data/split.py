"""Split code points into training and validation sets."""

import random
from collections import defaultdict

from hanzigen.charsets.registry import canonical


def split_codepoints(
    codepoints: list[int], ratios: tuple[float, float], seed: int
) -> tuple[list[int], list[int]]:
    """Return (train, val).

    A compatibility ideograph and its unified twin look nearly identical, so
    they always go to the same side. Otherwise validation would leak.
    """
    groups: defaultdict[int, list[int]] = defaultdict(list)
    for codepoint in codepoints:
        groups[canonical(codepoint)].append(codepoint)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    cut = round(len(keys) * ratios[0])
    train = sorted(c for key in keys[:cut] for c in groups[key])
    val = sorted(c for key in keys[cut:] for c in groups[key])
    if not train or not val:
        raise ValueError(
            f"cannot split {len(keys)} characters into {ratios}: one side is empty"
        )
    return train, val
