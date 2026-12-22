"""Character lists and code point helpers.

A list is a UTF-8 text file with one character per line. A charset is named by
the path of a list, or of a folder, which stands for every list in it. The
built-in lists are in data/charsets/.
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


def lists_in(charset: str | Path) -> list[Path]:
    """The list files `charset` stands for. Raises if it is neither a .txt file
    nor a folder that holds some."""
    path = Path(charset)
    if path.is_dir():
        files = sorted(path.rglob("*.txt"))
    else:
        files = [path] if path.suffix == ".txt" and path.is_file() else []
    if not files:
        raise ValueError(
            f"{str(charset)!r} is not a .txt list or a folder of them (the "
            f"built-in lists are in {CHARSETS_DIR}/)"
        )
    return files


def load_charset(*charsets: str | Path) -> list[int]:
    """Sorted union of the lists of `charsets`."""
    codepoints: set[int] = set()
    for charset in charsets:
        for file in lists_in(charset):
            codepoints.update(read_charset(file))
    return sorted(codepoints)


def charset_tree(others: Sequence[str] = ()) -> dict[str, list[Path]]:
    """Every folder and list of CHARSETS_DIR by its name there, such as `jp`,
    `jp/jis` and `jp/jis/l1`, parents before children, with the files it stands
    for. Then those of `others` that are somewhere else, by their own path."""
    tree: dict[str, list[Path]] = {}
    for file in sorted(CHARSETS_DIR.rglob("*.txt")):
        parts = file.relative_to(CHARSETS_DIR).with_suffix("").parts
        for depth in range(1, len(parts) + 1):
            tree.setdefault("/".join(parts[:depth]), []).append(file)
    tree = dict(sorted(tree.items(), key=lambda item: item[0].split("/")))
    for charset in others:
        if not Path(charset).is_relative_to(CHARSETS_DIR):
            tree[charset] = lists_in(charset)
    return tree
