"""Character lists and code point helpers.

A list is a UTF-8 text file with one character per line. The built-in lists are
in data/charsets/: by region and standard, and by topic in `topics/`. The lists
in `custom/` are the user's own.
"""

import unicodedata
from collections.abc import Sequence
from functools import cache
from pathlib import Path

CHARSETS_DIR = Path("data/charsets")

# The code points of the Han ideographs of Unicode 17.0, compatibility
# ideographs included: first and last of each run.
_HAN_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFA6D),
    (0xFA70, 0xFAD9),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B81D),
    (0x2B820, 0x2CEAD),
    (0x2CEB0, 0x2EBE0),
    (0x2EBF0, 0x2EE5D),
    (0x2F800, 0x2FA1D),
    (0x30000, 0x3134A),
    (0x31350, 0x33479),
)


@cache
def han_codepoints() -> frozenset[int]:
    return frozenset(c for first, last in _HAN_RANGES for c in range(first, last + 1))


def canonical(codepoint: int) -> int:
    """NFC form: maps a compatibility ideograph (U+FA4C) to its twin (U+793E)."""
    return ord(unicodedata.normalize("NFC", chr(codepoint)))


def read_charset(path: Path) -> list[int]:
    """Read a text file with one character per line."""
    codepoints = set()
    lines = path.read_text(encoding="utf-8-sig").split("\n")
    for number, line in enumerate(lines, start=1):
        char = line.strip()
        if not char:
            continue
        if len(char) != 1:
            raise ValueError(f"{path}:{number}: expected one character, got {char!r}")
        codepoints.add(ord(char))
    return sorted(codepoints)


def check_list(path: Path) -> None:
    """Raise unless `path` is a list file."""
    if path.is_dir():
        raise ValueError(f"{path} is a folder: name the .txt lists in it")
    if path.suffix != ".txt" or not path.is_file():
        raise ValueError(
            f"{str(path)!r} is not a .txt list (the built-in ones are in "
            f"{CHARSETS_DIR}/)"
        )


def load_charset(*lists: str | Path) -> list[int]:
    """Sorted union of `lists`."""
    codepoints: set[int] = set()
    for path in map(Path, lists):
        check_list(path)
        codepoints.update(read_charset(path))
    return sorted(codepoints)


def charset_tree(others: Sequence[str] = ()) -> dict[str, list[Path]]:
    """Every folder and list of CHARSETS_DIR by its name there, such as `jp`,
    `jp/jis` and `jp/jis/l1`, parents before children, with the files it stands
    for. Then the lists of `others` that are somewhere else, by their own path."""
    tree: dict[str, list[Path]] = {}
    for file in sorted(CHARSETS_DIR.rglob("*.txt")):
        parts = file.relative_to(CHARSETS_DIR).with_suffix("").parts
        for depth in range(1, len(parts) + 1):
            tree.setdefault("/".join(parts[:depth]), []).append(file)
    tree = dict(sorted(tree.items(), key=lambda item: item[0].split("/")))
    for charset in others:
        if not Path(charset).is_relative_to(CHARSETS_DIR):
            check_list(Path(charset))
            tree[charset] = [Path(charset)]
    return tree
