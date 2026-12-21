"""Which characters the target and reference fonts have."""

import json
from dataclasses import dataclass
from pathlib import Path

from hanzigen.charsets.registry import (
    PRESETS,
    canonical,
    files_of,
    han_codepoints,
    load_charset,
)
from hanzigen.fonts.stack import FontStack


def reference_codepoint(reference: FontStack, codepoint: int) -> int | None:
    """The code point to draw as the reference for `codepoint`.

    Compatibility ideographs fall back to their unified twin.
    """
    for candidate in (codepoint, canonical(codepoint)):
        if reference.glyph(candidate) is not None:
            return candidate
    return None


def drawable_han(fonts: FontStack) -> set[int]:
    """Han ideographs with a visible glyph."""
    return {c for c in fonts.codepoints() & han_codepoints() if fonts.glyph(c)}


def training_codepoints(drawable: set[int], reference: FontStack) -> list[int]:
    """The target's Han ideographs that the reference can draw too.

    The selected charset does not limit what is used for training.
    """
    return sorted(c for c in drawable if reference_codepoint(reference, c) is not None)


@dataclass(frozen=True)
class CharsetCoverage:
    """One charset, split by whether the font has each code point."""

    name: str
    covered: list[int]
    missing: list[int]

    @classmethod
    def of(cls, name: str, codepoints: list[int], has: set[int]) -> CharsetCoverage:
        return cls(
            name=name,
            covered=[c for c in codepoints if c in has],
            missing=[c for c in codepoints if c not in has],
        )

    @property
    def depth(self) -> int:
        return PRESETS.get(self.name, 0)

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
    charsets: list[CharsetCoverage]

    @classmethod
    def of(cls, has: set[int]) -> FontCoverage:
        """`has` holds the Han ideographs of the font."""
        return cls(
            han=len(has),
            charsets=[
                CharsetCoverage.of(name, load_charset(name), has) for name in PRESETS
            ],
        )

    def counts(self) -> dict[str, dict[str, int]]:
        return {
            c.name: {
                "total": c.total,
                "covered": len(c.covered),
                "missing": len(c.missing),
            }
            for c in self.charsets
        }

    def save_lists(self, directory: Path) -> None:
        """Write `covered/` and `missing/`, laid out like the charset files."""
        for charset in self.charsets:
            if files_of(charset.name) != [charset.name]:
                continue  # only leaves have a file
            for kind, codepoints in (
                ("covered", charset.covered),
                ("missing", charset.missing),
            ):
                path = directory / kind / f"{charset.name}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                text = "".join(f"{chr(c)}\n" for c in codepoints)
                path.write_text(text, encoding="utf-8")


@dataclass(frozen=True)
class CoverageReport:
    target: FontCoverage
    reference: FontCoverage
    trainable: int
    """Number of Han ideographs available for training."""

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        report: dict[str, object] = {"trainable": self.trainable}
        for label, font in (("target", self.target), ("reference", self.reference)):
            font.save_lists(directory / label)
            report[label] = {"han": font.han, "charsets": font.counts()}
        (directory / "coverage.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


@dataclass(frozen=True)
class GenerationPlan:
    """What `generate` would draw for a charset, estimated from the cmaps."""

    wanted: int
    """Characters in the charset."""
    missing: int
    """Of those, the characters the target font lacks."""
    drawable: int
    """Of the missing ones, those the reference font has a glyph for."""


def plan_generation(
    codepoints: list[int], target: FontStack, reference: FontStack
) -> GenerationPlan:
    """Like `generate`, but trusts the cmap of the reference font instead of
    reading its outlines, which is slow for the whole of Unihan."""
    has = reference.codepoints()
    missing = [c for c in codepoints if target.glyph(c) is None]
    drawable = [c for c in missing if c in has or canonical(c) in has]
    return GenerationPlan(len(codepoints), len(missing), len(drawable))


def analyze_coverage(target: FontStack, reference: FontStack) -> CoverageReport:
    drawable = drawable_han(target)
    return CoverageReport(
        target=FontCoverage.of(drawable),
        # Reading all ~100,000 outlines of the reference is slow, so trust its cmap.
        reference=FontCoverage.of(reference.codepoints() & han_codepoints()),
        trainable=len(training_codepoints(drawable, reference)),
    )
