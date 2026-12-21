"""Character set presets and code point helpers.

Presets form a tree such as `jp` > `jp/jis` > `jp/jis/l1`. Every leaf is a file
in `lists/`; every other node stands for all the leaves below it.
"""

import unicodedata
from functools import cache
from pathlib import Path

LISTS_DIR = Path(__file__).parent / "lists"

# group -> standard -> files, in the order they are listed to the user
TREE = {
    "unicode": {
        "core2020": ("all",),
        # Unicode blocks: the order characters were added, not how common they are.
        "unihan": (
            "basic",
            *(f"ext_{letter}" for letter in "abcdefghij"),
            "compat",
            "compat_supp",
        ),
    },
    "tw": {
        "big5": ("l1", "l2"),
        "moe": ("l1", "l2", "l3"),
        "jf7000": ("base", "ext_taiwan", "ext_naming", "ext_cantonese", "ext_japan"),
    },
    "cn": {"gb2312": ("l1", "l2"), "tgh": ("l1", "l2", "l3")},
    # Hong Kong's Big5 files are a copy of Taiwan's: a region only uses its own.
    "hk": {"big5": ("l1", "l2"), "hkscs": ("all",)},
    "jp": {"jis": ("l1", "l2", "l3", "l4"), "joyo": ("all",), "jinmeiyo": ("all",)},
    "kr": {"ksx1001": ("all",), "edu": ("all",)},
}


def _flatten() -> tuple[dict[str, int], dict[str, list[str]]]:
    depths, files = {}, {}
    for group, standards in TREE.items():
        depths[group], files[group] = 0, []
        for standard, parts in standards.items():
            name = f"{group}/{standard}"
            leaves = [f"{name}/{part}" for part in parts]
            depths[name], files[name] = 1, leaves
            files[group] += leaves
            depths |= dict.fromkeys(leaves, 2)
            files |= {leaf: [leaf] for leaf in leaves}
    return depths, files


# PRESETS maps every preset name to its depth, parents before children.
PRESETS, _FILES = _flatten()


def files_of(preset: str) -> list[str]:
    return _FILES[preset]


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


@cache
def _read_preset_file(name: str) -> frozenset[int]:
    return frozenset(read_charset(LISTS_DIR / f"{name}.txt"))


def load_charset(*charsets: str | Path) -> list[int]:
    """Sorted union of presets and custom charset files."""
    codepoints: set[int] = set()
    for charset in charsets:
        if str(charset) in PRESETS:
            for name in files_of(str(charset)):
                codepoints |= _read_preset_file(name)
        else:
            codepoints.update(read_charset(Path(charset)))
    return sorted(codepoints)


@cache
def han_codepoints() -> frozenset[int]:
    """Every Han ideograph in Unicode 17.0, compatibility ideographs included."""
    return frozenset(load_charset("unicode/unihan"))
