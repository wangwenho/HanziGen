from pathlib import Path

import yaml

from hanzigen.charsets.registry import read_charset
from hanzigen.data.split import split_codepoints


def load_or_create_splits(
    directory: Path,
    codepoints: list[int],
    ratios: tuple[float, float],
    seed: int,
) -> tuple[list[int], list[int]]:
    """Return (train, val). Existing files are used as they are, so every stage
    sees the same split and a hand-written one is respected. A split made here
    records its settings and is not reused with others."""
    paths = (directory / "train.txt", directory / "val.txt")
    record = directory / "split.yaml"
    settings = {"split_ratios": list(ratios), "split_seed": seed}
    if all(path.is_file() for path in paths):
        if record.is_file() and yaml.safe_load(record.read_text("utf-8")) != settings:
            raise ValueError(
                f"{directory} was split with other settings (see {record.name}). "
                "Change them back, use another name, or delete the folder."
            )
        train, val = (read_charset(path) for path in paths)
        unknown = set(train + val) - set(codepoints)
        if unknown:
            raise ValueError(
                f"{directory} lists {len(unknown)} characters the fonts do not "
                "have. Delete the folder to split again."
            )
        return train, val

    train, val = split_codepoints(codepoints, ratios, seed)
    directory.mkdir(parents=True, exist_ok=True)
    for path, split in zip(paths, (train, val), strict=True):
        path.write_text("".join(f"{chr(c)}\n" for c in split), encoding="utf-8")
    record.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return train, val
