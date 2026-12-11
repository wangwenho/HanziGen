"""Which characters the target and reference fonts have."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from hanzigen.charsets.registry import (
    GROUPS,
    canonical,
    han_codepoints,
    load_charset,
    preset_tree,
)
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack


def reference_codepoint(reference: FontStack, codepoint: int) -> int | None:
    """The code point to draw as the reference for `codepoint`.

    Compatibility ideographs fall back to their unified twin when the reference
    font does not have them.
    """
    for candidate in (codepoint, canonical(codepoint)):
        if reference.glyph(candidate) is not None:
            return candidate
    return None


def training_codepoints(target: FontStack, reference: FontStack) -> list[int]:
    """Every Han ideograph both fonts can draw. Not limited by the charset."""
    return sorted(
        codepoint
        for codepoint in target.codepoints() & han_codepoints()
        if target.glyph(codepoint) is not None
        and reference_codepoint(reference, codepoint) is not None
    )


def _write_charset(path: Path, codepoints: list[int]) -> None:
    path.write_text("".join(f"{chr(c)}\n" for c in codepoints), encoding="utf-8")


@dataclass(frozen=True)
class CharsetCoverage:
    """The code points of one charset, split by whether the font has them."""

    name: str
    covered: list[int]
    missing: list[int]
    depth: int = 0
    """Level in the preset tree: 0 for a region, 1 for a standard, and so on."""

    @classmethod
    def of(
        cls, name: str, codepoints: list[int], has: set[int], depth: int = 0
    ) -> "CharsetCoverage":
        return cls(
            name=name,
            covered=[c for c in codepoints if c in has],
            missing=[c for c in codepoints if c not in has],
            depth=depth,
        )

    @property
    def total(self) -> int:
        return len(self.covered) + len(self.missing)

    @property
    def percent(self) -> int:
        """Rounded down, so 100 means nothing is missing."""
        return len(self.covered) * 100 // self.total if self.total else 0


@dataclass(frozen=True)
class FontCoverage:
    """How much of every preset one font has."""

    han: int
    """Number of Han ideographs in the font."""
    charsets: list[CharsetCoverage]

    @classmethod
    def of(cls, has: set[int]) -> "FontCoverage":
        """`has` holds the Han ideographs of the font."""
        return cls(
            han=len(has),
            charsets=[
                CharsetCoverage.of(name, load_charset(name), has, depth)
                for name, depth in preset_tree()
            ],
        )

    def counts(self) -> dict[str, dict[str, int]]:
        return {
            charset.name: {
                "total": charset.total,
                "covered": len(charset.covered),
                "missing": len(charset.missing),
            }
            for charset in self.charsets
        }

    def save_lists(self, directory: Path) -> None:
        """Write `missing/` and `covered/`, laid out like the charset files.

        So `missing/jp/joyo/all.txt` holds the characters of `jp/joyo` the font
        lacks. Regions and standards have no file of their own.
        """
        for charset in self.charsets:
            if charset.name in GROUPS:
                continue
            lists = {"covered": charset.covered, "missing": charset.missing}
            for kind, codepoints in lists.items():
                path = directory / kind / f"{charset.name}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_charset(path, codepoints)


@dataclass(frozen=True)
class CoverageReport:
    """What the two fonts have. It does not depend on what will be generated."""

    target: FontCoverage
    reference: FontCoverage
    trainable: int
    """Number of Han ideographs available for training."""
    clipped: list[int]
    """Code points of the target font that do not fit in the canvas."""
    required_padding: float
    """Smallest padding at which nothing is clipped, rounded up to 0.01."""

    def save(self, directory: Path) -> None:
        """Write `coverage.json`, `clipped.txt`, and the lists of both fonts."""
        directory.mkdir(parents=True, exist_ok=True)
        _write_charset(directory / "clipped.txt", self.clipped)
        self.target.save_lists(directory / "target")
        self.reference.save_lists(directory / "reference")

        report = {
            "trainable": self.trainable,
            "clipped": len(self.clipped),
            "required_padding": self.required_padding,
            "target": {"han": self.target.han, "charsets": self.target.counts()},
            "reference": {
                "han": self.reference.han,
                "charsets": self.reference.counts(),
            },
        }
        (directory / "coverage.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


def analyze_coverage(renderer: GlyphRenderer, reference: FontStack) -> CoverageReport:
    """Compare both fonts against every preset. `renderer` draws the target."""
    target = renderer.fonts

    has, clipped, widest = set(), [], 0.0
    for codepoint in sorted(target.codepoints() & han_codepoints()):
        glyph = target.glyph(codepoint)
        if glyph is None:
            continue
        has.add(codepoint)
        needed = renderer.required_padding(glyph)
        widest = max(widest, needed)
        if needed > renderer.padding:
            clipped.append(codepoint)

    return CoverageReport(
        target=FontCoverage.of(has),
        # The reference font has around 100,000 characters, and reading every
        # outline takes too long, so its character map is trusted.
        reference=FontCoverage.of(reference.codepoints() & han_codepoints()),
        trainable=len(training_codepoints(target, reference)),
        clipped=clipped,
        required_padding=math.ceil(widest * 100) / 100,
    )
