"""The names of the new font and of its files."""

import re
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont

from hanzigen.terminal import warn


def rename(font: TTFont, family: str, volume: int) -> None:
    """Call the font `family`, keeping its style.

    So it installs beside the original. Each further volume is a family too.
    """
    names = font["name"]
    if volume > 1:
        family = f"{family} {volume}"
    style = names.getDebugName(17) or names.getDebugName(2) or "Regular"
    # A font with many weights keeps the weight in its legacy family name (ID 1),
    # after the family name proper (ID 16).
    legacy, preferred = names.getDebugName(1) or "", names.getDebugName(16)
    weight = ""
    if preferred and legacy.startswith(preferred):
        weight = legacy[len(preferred) :]
    full = family if style == "Regular" else f"{family} {style}"
    # PostScript names are at most 63 characters of printable ASCII, without
    # spaces or brackets.
    plain = [re.sub(r"[^A-Za-z0-9-]", "", part) for part in (family, style)]
    postscript = f"{plain[0] or f'HanziGen{volume}'}-{plain[1] or 'Regular'}"[:63]
    texts = {
        1: family + weight,
        3: postscript,
        4: full,
        6: postscript,
        16: family,
        18: full,
        21: family,
    }
    for record in list(names.names):
        if record.nameID not in texts:
            continue
        text = texts[record.nameID]
        key = (record.nameID, record.platformID, record.platEncID, record.langID)
        # Old Macintosh records cannot hold most names, so they are dropped.
        if record.platformID == 1 and not text.isascii():
            names.removeNames(*key)
        else:
            names.setName(text, *key)
    if "CFF " in font:
        # CFF has names of its own, in ASCII only.
        cff: Any = font["CFF "].cff
        top = cff[cff.fontNames[0]]
        top.FamilyName = family if family.isascii() else postscript
        top.FullName = full if full.isascii() else postscript
        cff.fontNames[0] = postscript


def warn_of_stale(output: Path, written: list[Path], family: str) -> None:
    """Say which volumes an earlier run left that this one did not write."""
    volume_name = re.compile(rf"{re.escape(family)}(-\d+)?\.(ttf|otf)")
    stale = sorted(
        p for p in set(output.iterdir()) - set(written) if volume_name.fullmatch(p.name)
    )
    if stale:
        names = ", ".join(path.name for path in stale)
        warn("package", f"from an earlier run, not updated: {names}")
