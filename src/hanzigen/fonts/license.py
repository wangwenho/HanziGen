"""What the license of the target font asks of a modified copy of it."""

import re
from pathlib import Path

from fontTools.ttLib import TTFont

_FILES = ("OFL", "LICENSE", "LICENCE", "COPYING")
# Name table records that hold the copyright and the license.
_NAME_IDS = (0, 13)
# "... with Reserved Font Name 'Source'." and its variants.
_DECLARATION = re.compile(r"with\s+Reserved\s+Font\s+Names?\s*:?\s*", re.IGNORECASE)
_QUOTED = re.compile(r"""\s*,?\s*(?:(?:and|&)\s+)?["'‘“]([^"'’”\n]+)["'’”]""")
_UNQUOTED = re.compile(r"[^.,;()<>\n]*")


def license_files(font: Path) -> list[Path]:
    """The license files next to `font`."""
    return sorted(
        path
        for path in font.parent.iterdir()
        if path.is_file() and path.name.upper().startswith(_FILES)
    )


def declared_names(text: str) -> list[str]:
    """The Reserved Font Names that `text` declares."""
    names = []
    for declaration in _DECLARATION.finditer(text):
        position = declaration.end()
        quoted = []
        while found := _QUOTED.match(text, position):
            quoted.append(found[1])
            position = found.end()
        if not quoted:
            unquoted = _UNQUOTED.match(text, position)
            quoted = [unquoted[0]] if unquoted else []
        names += [name.strip() for name in quoted if name.strip()]
    return names


def check_family_name(font: Path, family: str) -> None:
    """Raise if `family` uses a Reserved Font Name of `font`: a modified version
    may not be shown to users under it, nor under any word of it (OFL FAQ 5.4).
    Only declarations in the font and in the license files next to it are seen."""
    with TTFont(font, fontNumber=0) as opened:
        texts = [
            record.toUnicode()
            for record in opened["name"].names
            if record.nameID in _NAME_IDS
        ]
    texts += [
        path.read_text(encoding="utf-8", errors="replace")
        for path in license_files(font)
    ]
    for reserved in (name for text in texts for name in declared_names(text)):
        for word in reserved.split():
            if word.casefold() in family.casefold():
                raise ValueError(
                    f"package.family_name {family!r} uses {word!r}, a Reserved "
                    f"Font Name of {font.name}: choose another name."
                )
