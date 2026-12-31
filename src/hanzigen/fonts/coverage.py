"""Which characters the target and reference fonts have."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hanzigen.charsets import (
    CHARSETS_DIR,
    canonical,
    charset_tree,
    han_codepoints,
    read_charset,
)
from hanzigen.files import write_json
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
    depth: int = 0
    """How deep in the folders of the built-in lists."""
    save_as: str | None = None
    """Where its character lists go, without `.txt`; None for a folder."""

    @classmethod
    def of(
        cls,
        name: str,
        codepoints: list[int],
        has: set[int],
        depth: int = 0,
        save_as: str | None = None,
    ) -> CharsetCoverage:
        return cls(
            name=name,
            covered=[c for c in codepoints if c in has],
            missing=[c for c in codepoints if c not in has],
            depth=depth,
            save_as=save_as,
        )

    @property
    def total(self) -> int:
        return len(self.covered) + len(self.missing)

    @property
    def percent(self) -> int:
        """Rounded down, so 100 means nothing is missing."""
        return len(self.covered) * 100 // self.total if self.total else 0


@dataclass(frozen=True)
class Charset:
    """What to report a font against."""

    name: str
    codepoints: list[int]
    depth: int
    save_as: str | None


def _charsets(configured: Sequence[str]) -> list[Charset]:
    """Every built-in folder and list, and the configured others.

    A built-in one is named relative to CHARSETS_DIR, and a folder ends in a slash;
    a folder is left out if it holds a single list.
    """
    lists: dict[Path, list[int]] = {}
    charsets = []
    for name, files in charset_tree(configured).items():
        for file in files:
            if file not in lists:
                lists[file] = read_charset(file)
        codepoints = sorted({c for file in files for c in lists[file]})
        if name in configured and not Path(name).is_relative_to(CHARSETS_DIR):
            charset = Charset(name, codepoints, 0, f"other/{Path(name).stem}")
        elif files == [CHARSETS_DIR / f"{name}.txt"]:
            depth = name.count("/")
            charset = Charset(f"{name}.txt", codepoints, depth, name)
        elif len(files) > 1:
            charset = Charset(f"{name}/", codepoints, name.count("/"), None)
        else:
            continue  # the list itself says it all
        charsets.append(charset)
    return charsets


@dataclass(frozen=True)
class FontCoverage:
    """How much of every charset one font has."""

    han: int
    charsets: list[CharsetCoverage]

    @classmethod
    def of(
        cls, has_han: set[int], has: set[int], charsets: list[Charset]
    ) -> FontCoverage:
        """Split every charset by what the font has.

        `has_han` holds the Han ideographs of the font, `has` all of its code points
        that the charsets ask for.
        """
        return cls(
            han=len(has_han),
            charsets=[
                CharsetCoverage.of(c.name, c.codepoints, has, c.depth, c.save_as)
                for c in charsets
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

    def save_lists(self, directory: Path) -> list[Path]:
        """Write `covered/` and `missing/`, and return the files written.

        They are laid out like data/charsets/; lists from elsewhere go into `other/`.
        """
        written = []
        for charset in self.charsets:
            if charset.save_as is None:
                continue  # only single lists have a file
            for kind, codepoints in (
                ("covered", charset.covered),
                ("missing", charset.missing),
            ):
                path = directory / kind / f"{charset.save_as}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                text = "".join(f"{chr(c)}\n" for c in codepoints)
                path.write_text(text, encoding="utf-8")
                written.append(path)
        return written


@dataclass(frozen=True)
class CoverageReport:
    target: FontCoverage
    reference: FontCoverage
    trainable: int
    """Number of Han ideographs available for training."""

    def save(self, directory: Path, keep: Sequence[str] = ()) -> None:
        """Write the report and delete the lists of an earlier one.

        Lists named in `keep` are left alone.
        """
        directory.mkdir(parents=True, exist_ok=True)
        report: dict[str, object] = {"trainable": self.trainable}
        current = {Path(path).resolve() for path in keep}
        for label, font in (("target", self.target), ("reference", self.reference)):
            written = font.save_lists(directory / label)
            current.update(path.resolve() for path in written)
            report[label] = {"han": font.han, "charsets": font.counts()}
        for label in ("target", "reference"):
            _delete_other_lists(directory / label, current)
        write_json(directory / "coverage.json", report)


def _delete_other_lists(directory: Path, current: set[Path]) -> None:
    """Such as the lists of a charset that was renamed, and their folders."""
    # Deepest first, so a folder is empty by the time it is looked at.
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_dir():
            if not any(path.iterdir()):
                path.rmdir()
        elif path.suffix == ".txt" and path.resolve() not in current:
            path.unlink()


@dataclass(frozen=True)
class GenerationPlan:
    """What `generate` would draw for a charset, estimated from the cmaps."""

    wanted: int
    """Characters in the charset."""
    asked: int
    """Of those, what is to be drawn: what the target font lacks, or all."""
    drawable: int
    """Of the asked ones, those the reference font has a glyph for."""


def plan_generation(
    codepoints: list[int],
    target: FontStack,
    reference: FontStack,
    missing_only: bool = True,
) -> GenerationPlan:
    """Estimate what `generate` would draw.

    It trusts the cmap of the reference font instead of reading its outlines, which
    is slow for the whole of Unihan.
    """
    has = reference.codepoints()
    asked = [c for c in codepoints if not missing_only or target.glyph(c) is None]
    drawable = [c for c in asked if c in has or canonical(c) in has]
    return GenerationPlan(len(codepoints), len(asked), len(drawable))


def analyze_coverage(
    target: FontStack, reference: FontStack, configured: Sequence[str] = ()
) -> CoverageReport:
    """Every built-in charset, and the `configured` ones from elsewhere."""
    charsets = _charsets(configured)
    drawable = drawable_han(target)
    # A list of your own may hold more than Han ideographs.
    others = {c for charset in charsets for c in charset.codepoints} - han_codepoints()
    in_target = drawable | {c for c in others if target.glyph(c)}
    # Reading all ~100,000 outlines of the reference is slow, so trust its cmap.
    has = reference.codepoints()
    return CoverageReport(
        target=FontCoverage.of(drawable, in_target, charsets),
        reference=FontCoverage.of(has & han_codepoints(), has, charsets),
        trainable=len(training_codepoints(drawable, reference)),
    )
