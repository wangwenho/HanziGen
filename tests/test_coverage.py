import json
from pathlib import Path

import pytest
from conftest import MakeFont

from hanzigen.charsets.registry import DATA_DIR, preset_tree
from hanzigen.cli import coverage_color, main
from hanzigen.fonts.coverage import (
    CharsetCoverage,
    analyze_coverage,
    training_codepoints,
)
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack

BOX = (100, 0, 900, 800)
WIDE = (-200, 0, 900, 800)  # sticks out 20% on the left
ONE, TWO, THREE, FOUR = (ord(c) for c in "一二三四")
SHE, SHE_COMPAT = 0x793E, 0xFA4C


@pytest.fixture
def fonts(make_font: MakeFont) -> tuple[Path, Path]:
    target = make_font({ONE: BOX, TWO: None, SHE: WIDE}, name="target")
    reference = make_font({ONE: BOX, TWO: BOX, THREE: BOX, SHE: BOX}, name="reference")
    return target, reference


def test_coverage(fonts: tuple[Path, Path]) -> None:
    target, reference = fonts

    report = analyze_coverage(GlyphRenderer(FontStack(target)), FontStack(reference))

    assert report.trainable == 2
    assert report.clipped == [SHE]
    assert report.required_padding == pytest.approx(0.2)
    names = [n for n, _ in preset_tree()]
    assert [c.name for c in report.target.charsets] == names
    assert [c.name for c in report.reference.charsets] == names
    # The target has 一 and 社, both of which are in Core 2020. TWO has an empty
    # glyph, and a compatibility ideograph is a code point of its own.
    core2020 = {c.name: c for c in report.target.charsets}["unicode/core2020"]
    assert core2020.covered == [ONE, SHE]
    assert TWO in core2020.missing
    assert (report.target.han, report.reference.han) == (2, 4)
    reference_core = {c.name: c for c in report.reference.charsets}["unicode/core2020"]
    assert reference_core.covered == sorted([ONE, TWO, THREE, SHE])


def test_training_set_needs_both_fonts(fonts: tuple[Path, Path]) -> None:
    target, reference = fonts

    assert training_codepoints(FontStack(target), FontStack(reference)) == [ONE, SHE]


def test_analyze_command(
    fonts: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target, reference = fonts
    monkeypatch.chdir(tmp_path)

    code = main(
        [
            "analyze",
            "--name=demo",
            f"--font.target={target}",
            f"--font.reference={reference}",
        ]
    )

    assert code == 0
    output = tmp_path / "outputs" / "demo" / "coverage"
    # Both fonts get `missing/` and `covered/`, which mirror the charset files.
    expected = {p.relative_to(DATA_DIR) for p in DATA_DIR.rglob("*.txt")}
    for font in ("target", "reference"):
        for kind in ("missing", "covered"):
            folder = output / font / kind
            assert {p.relative_to(folder) for p in folder.rglob("*.txt")} == expected
    assert (output / "clipped.txt").read_text(encoding="utf-8") == "社\n"
    saved = json.loads((output / "coverage.json").read_text())
    assert saved["trainable"] == 2
    assert saved["target"]["charsets"]["jp/jis/l1"]["total"] == 2965
    assert saved["reference"]["han"] == 4
    printed = capsys.readouterr().out
    assert "Ready for training: 2 Chinese characters" in printed
    assert "do not fit" in printed
    assert "covered" in printed
    assert "reference" in printed
    assert "    jp/jis/l1" in printed
    assert "jp/joyo/all" not in printed


def test_font_without_chinese_characters(
    make_font: MakeFont,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = make_font({ord("A"): BOX}, name="latin")
    reference = make_font({ONE: BOX}, name="reference")
    monkeypatch.chdir(tmp_path)

    main(
        [
            "analyze",
            "--name=demo",
            f"--font.target={target}",
            f"--font.reference={reference}",
        ]
    )

    printed = capsys.readouterr().out
    assert "Not usable" in printed
    assert "inference.charset" not in printed


@pytest.mark.parametrize(
    ("percent", "color"),
    [(0, "red"), (49, "red"), (50, "yellow"), (99, "yellow"), (100, "green")],
)
def test_coverage_color(percent: int, color: str) -> None:
    assert coverage_color(percent) == color


@pytest.mark.parametrize(
    ("covered", "percent"), [(0, 0), (1, 0), (2132, 99), (2136, 100)]
)
def test_percent_is_rounded_down(covered: int, percent: int) -> None:
    codepoints = list(range(2136))

    charset = CharsetCoverage.of("joyo", codepoints, set(codepoints[:covered]))

    assert charset.percent == percent


def test_missing_jigmo_says_how_to_get_it(
    fonts: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target, _ = fonts
    monkeypatch.chdir(tmp_path)

    code = main(["analyze", "--name=demo", f"--font.target={target}"])

    assert code == 1
    assert "hanzigen fetch" in capsys.readouterr().err


def test_missing_font_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["analyze", "--name=demo", f"--font.target={tmp_path}"])

    assert code == 1
    assert "no font file" in capsys.readouterr().err
