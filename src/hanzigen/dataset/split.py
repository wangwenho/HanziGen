"""Split code points into training and validation sets, and keep the split."""

import random
from collections import defaultdict

from hanzigen.charsets import canonical, read_charset
from hanzigen.files import read_json, write_json, written_whole
from hanzigen.paths import RunPaths


def split_codepoints(
    codepoints: list[int], ratios: tuple[float, float], seed: int
) -> tuple[list[int], list[int]]:
    """Return (train, val)."""
    # Compatibility twins look alike, so splitting them would leak into validation.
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


def load_or_create_splits(
    paths: RunPaths,
    codepoints: list[int],
    ratios: tuple[float, float],
    seed: int,
) -> tuple[list[int], list[int]]:
    """Return (train, val), making and keeping the split.

    Existing files are used as they are, so every stage sees the same split and a
    hand-written one is respected. A split made here records its settings and is
    not reused with others.
    """
    files = (paths.split_file("train"), paths.split_file("val"))
    record = paths.split_record
    directory = paths.splits_dir
    settings = {"split_ratios": list(ratios), "split_seed": seed}
    if all(file.is_file() for file in files):
        if record.is_file() and read_json(record) != settings:
            raise ValueError(
                f"{directory} was split with other settings (see {record.name}). "
                "Change them back, use another name, or delete the folder."
            )
        train, val = (read_charset(file) for file in files)
        unknown = set(train + val) - set(codepoints)
        if unknown:
            raise ValueError(
                f"{directory} lists {len(unknown)} characters the fonts do not "
                "have. Delete the folder to split again."
            )
        return train, val

    train, val = split_codepoints(codepoints, ratios, seed)
    # The record first: if this stops half way, the files are made again; a split
    # without a record would be taken for one of your own.
    write_json(record, settings)
    for file, split in zip(files, (train, val), strict=True):
        with written_whole(file) as partial:
            partial.write_text("".join(f"{chr(c)}\n" for c in split), encoding="utf-8")
    return train, val
