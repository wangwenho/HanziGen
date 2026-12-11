"""Load character sets and normalize compatibility ideographs.

Presets form a tree of group, standard and level. `data/` holds one file per
level, e.g. `data/jp/jis/l1.txt`; `jp/jis` stands for all the JIS levels, and
`jp` for everything used in Japan. A standard without levels has a single file
named `all.txt`. The `unicode` group is not tied to a region.

The files keep the code points of their source standard, including CJK
compatibility ideographs, and coverage is counted in code points: a font needs a
glyph for each of them. `canonical` maps a compatibility ideograph to its
unified twin, for the places where the two must be treated as one.
"""

import unicodedata
from collections.abc import Sequence
from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# Each name stands for the presets listed under it. Names that are not keys here
# are files.
GROUPS = {
    "unicode": ("unicode/core2020", "unicode/unihan"),
    "unicode/core2020": ("unicode/core2020/all",),
    # Every Han ideograph in Unicode, split by block: the order in which they
    # were added, not how common they are.
    "unicode/unihan": (
        "unicode/unihan/basic",
        "unicode/unihan/ext_a",
        "unicode/unihan/ext_b",
        "unicode/unihan/ext_c",
        "unicode/unihan/ext_d",
        "unicode/unihan/ext_e",
        "unicode/unihan/ext_f",
        "unicode/unihan/ext_g",
        "unicode/unihan/ext_h",
        "unicode/unihan/ext_i",
        "unicode/unihan/ext_j",
        "unicode/unihan/compat",
        "unicode/unihan/compat_supp",
    ),
    "tw": ("tw/big5", "tw/moe", "tw/jf7000"),
    # justfont's set: a base pack and extension packs, not levels of frequency.
    "tw/jf7000": (
        "tw/jf7000/base",
        "tw/jf7000/ext_taiwan",
        "tw/jf7000/ext_naming",
        "tw/jf7000/ext_cantonese",
        "tw/jf7000/ext_japan",
    ),
    "tw/big5": ("tw/big5/l1", "tw/big5/l2"),
    "tw/moe": ("tw/moe/l1", "tw/moe/l2", "tw/moe/l3"),
    "cn": ("cn/gb2312", "cn/tgh"),
    "cn/gb2312": ("cn/gb2312/l1", "cn/gb2312/l2"),
    "cn/tgh": ("cn/tgh/l1", "cn/tgh/l2", "cn/tgh/l3"),
    # Hong Kong uses Big5 plus its own supplement. Its Big5 files are a copy of
    # Taiwan's, so that every region holds all its characters in its own folder.
    "hk": ("hk/big5", "hk/hkscs"),
    "hk/big5": ("hk/big5/l1", "hk/big5/l2"),
    "hk/hkscs": ("hk/hkscs/all",),
    "jp": ("jp/jis", "jp/joyo", "jp/jinmeiyo"),
    "jp/jis": ("jp/jis/l1", "jp/jis/l2", "jp/jis/l3", "jp/jis/l4"),
    "jp/joyo": ("jp/joyo/all",),
    "jp/jinmeiyo": ("jp/jinmeiyo/all",),
    "kr": ("kr/ksx1001", "kr/edu"),
    "kr/ksx1001": ("kr/ksx1001/all",),
    "kr/edu": ("kr/edu/all",),
}
TOP_LEVEL = ("unicode", "tw", "cn", "hk", "jp", "kr")


def preset_tree() -> list[tuple[str, int]]:
    """Every preset with its depth, each group followed by its members."""

    def walk(name: str, depth: int) -> list[tuple[str, int]]:
        rows = [(name, depth)]
        for member in GROUPS.get(name, ()):
            rows += walk(member, depth + 1)
        return rows

    return [row for name in TOP_LEVEL for row in walk(name, 0)]


def files_of(name: str) -> list[str]:
    """The files behind a preset; a custom path is returned as it is."""
    if name not in GROUPS:
        return [name]
    return [file for member in GROUPS[name] for file in files_of(member)]


def canonical(codepoint: int) -> int:
    """The NFC form, e.g. U+FA4C becomes U+793E."""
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


def load_parts(charsets: Sequence[str | Path]) -> dict[str, list[int]]:
    """Code points of each file behind the given names, keyed by name.

    A name is a region ("jp"), a standard ("jp/jis"), a level ("jp/jis/l1"),
    or the path of a custom file.
    """
    parts = {}
    for charset in charsets:
        for name in files_of(str(charset)):
            preset = DATA_DIR / f"{name}.txt"
            parts[name] = read_charset(preset if preset.is_file() else Path(name))
    return parts


def load_charset(*charsets: str | Path) -> list[int]:
    """All code points of the given charsets, without duplicates."""
    return sorted(set().union(*load_parts(charsets).values()))


@cache
def han_codepoints() -> frozenset[int]:
    """Every Han ideograph in Unicode 17.0, compatibility ideographs included."""
    return frozenset(load_charset("unicode/unihan"))
