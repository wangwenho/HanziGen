import json
from pathlib import Path

import pytest
from conftest import MakeFont

from hanzigen.charsets import CHARSETS_DIR, charset_tree
from hanzigen.cli import main
from hanzigen.cli.tables import coverage_color
from hanzigen.fonts.coverage import (
    CharsetCoverage,
    analyze_coverage,
    training_codepoints,
)
from hanzigen.fonts.stack import FontStack

BOX = (100, 0, 900, 800)
ONE, TWO, THREE, SHE = (ord(c) for c in "一二三社")


@pytest.fixture
def fonts(make_font: MakeFont) -> tuple[Path, Path]:
    target = make_font({ONE: BOX, TWO: None, SHE: BOX}, name="target")
    reference = make_font({ONE: BOX, TWO: BOX, THREE: BOX, SHE: BOX}, name="reference")
    return target, reference


def test_coverage(fonts: tuple[Path, Path]) -> None:
    target, reference = fonts

    report = analyze_coverage(FontStack(target), FontStack(reference))

    assert report.trainable == 2
    assert (report.target.han, report.reference.han) == (2, 4)
    target_core = {c.name: c for c in report.target.charsets}["unicode/core2020"]
    names = [name for name in charset_tree() if not name.endswith("/all")]
    assert [c.name for c in report.target.charsets] == names
    assert target_core.covered == [ONE, SHE]
    assert TWO in target_core.missing  # its glyph is empty
    reference_core = {c.name: c for c in report.reference.charsets}["unicode/core2020"]
    assert reference_core.covered == sorted([ONE, TWO, THREE, SHE])


def test_training_set_needs_both_fonts(make_font: MakeFont) -> None:
    reference = FontStack(make_font({ONE: BOX}, name="reference"))

    assert training_codepoints({ONE, TWO}, reference) == [ONE]


def test_analyze_command(
    charsets: None,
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
    output = tmp_path / "outputs" / "demo" / "analyze"
    # `covered/` and `missing/` mirror the lists in data/charsets/.
    lists = tmp_path / CHARSETS_DIR
    expected = {
        p.relative_to(lists) for p in lists.rglob("*.txt", recurse_symlinks=True)
    }
    for font in ("target", "reference"):
        for kind in ("missing", "covered"):
            folder = output / font / kind
            assert {p.relative_to(folder) for p in folder.rglob("*.txt")} == expected
    saved = json.loads((output / "coverage.json").read_text())
    assert saved["trainable"] == 2
    assert saved["target"]["charsets"]["jp/jis/l1"]["total"] == 2965
    assert saved["reference"]["han"] == 4
    printed = capsys.readouterr().out
    assert "Ready for training: 2 Chinese characters" in printed
    assert "covered" in printed
    assert "reference" in printed
    assert "    jp/jis/l1" in printed


def test_font_without_chinese_characters(
    charsets: None,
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
    assert "generate.charset" not in printed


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
    charsets: None,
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
    # Set the reference too: the default only exists where Jigmo was fetched.
    flags = [f"--font.target={tmp_path}", f"--font.reference={tmp_path}"]

    code = main(["analyze", "--name=demo", *flags])

    assert code == 1
    assert "no font file" in capsys.readouterr().err


def test_your_own_list_is_analyzed_too(
    charsets: None,
    fonts: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target, reference = fonts
    monkeypatch.chdir(tmp_path)
    Path("mine.txt").write_text("一\n二\n", encoding="utf-8")
    flags = [f"--font.target={target}", f"--font.reference={reference}"]

    assert (
        main(["analyze", "--name=demo", *flags, "--generate.charset", "mine.txt"]) == 0
    )

    output = Path("outputs/demo/analyze")
    saved = json.loads((output / "coverage.json").read_text())
    assert saved["target"]["charsets"]["mine.txt"] == {
        "total": 2,
        "covered": 1,
        "missing": 1,
    }
    assert saved["reference"]["charsets"]["mine.txt"]["covered"] == 2
    missing = output / "target" / "missing" / "other" / "mine.txt"
    assert missing.read_text("utf-8") == "二\n"
    assert "mine.txt" in capsys.readouterr().out
