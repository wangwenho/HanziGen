"""Coverage reports and `analyze`."""

import json
from pathlib import Path

import pytest
from helpers import MakeFont

from hanzigen.charsets import CHARSETS_DIR
from hanzigen.cli import main
from hanzigen.fonts import jigmo
from hanzigen.fonts.coverage import (
    CharsetCoverage,
    analyze_coverage,
    training_codepoints,
)
from hanzigen.fonts.stack import FontStack
from hanzigen.fonts.table import coverage_color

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
    core = "unicode/core2020/all.txt"
    rows = {c.name: c for c in report.target.charsets}
    # Every list is named by its path; a folder of one list has no row.
    assert {
        p.relative_to(CHARSETS_DIR).as_posix() for p in CHARSETS_DIR.rglob("*.txt")
    } <= set(rows)
    assert "jp/jis/" in rows
    assert "jp/joyo/" not in rows
    target_core = rows[core]
    assert target_core.covered == [ONE, SHE]
    assert TWO in target_core.missing  # its glyph is empty
    reference_core = {c.name: c for c in report.reference.charsets}[core]
    assert reference_core.covered == sorted([ONE, TWO, THREE, SHE])


def test_training_set_needs_both_fonts(make_font: MakeFont) -> None:
    reference = FontStack(make_font({ONE: BOX}, name="reference"))

    assert training_codepoints({ONE, TWO}, reference) == [ONE]


def analyze(*flags: str) -> int:
    """Run `analyze` with a config of the defaults and `flags`."""
    Path("demo.yaml").touch()
    return main(["analyze", "--config", "demo.yaml", *flags])


def test_analyze_command(
    charsets: None,
    fonts: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target, reference = fonts
    monkeypatch.chdir(tmp_path)

    code = analyze(
        f"--font.target={target.parent}", f"--font.reference={reference.parent}"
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
    assert saved["target"]["charsets"]["jp/jis/l1.txt"]["total"] == 2965
    assert saved["reference"]["han"] == 4
    printed = capsys.readouterr().out
    assert "2 to learn from" in printed
    assert "covered" in printed
    assert "reference" in printed
    assert "jp/jis/l1.txt" in printed
    assert "data/charsets/jp" not in printed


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

    analyze(f"--font.target={target.parent}", f"--font.reference={reference.parent}")

    printed = capsys.readouterr().out
    assert "not usable" in printed
    assert "generate.charsets" not in printed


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


def test_missing_jigmo_is_downloaded(
    charsets: None,
    fonts: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, reference = fonts
    monkeypatch.chdir(tmp_path)

    def download(directory: Path = jigmo.DEFAULT_DIR) -> Path:
        directory.mkdir(parents=True)
        (directory / "Jigmo.ttf").write_bytes(reference.read_bytes())
        return directory

    monkeypatch.setattr(jigmo, "ensure_jigmo", download)

    assert analyze(f"--font.target={target.parent}") == 0
    assert (jigmo.DEFAULT_DIR / "Jigmo.ttf").is_file()


def test_missing_font_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    charsets: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("empty").mkdir()
    # Set the reference too: the default would be downloaded.
    flags = ["--font.target=empty", "--font.reference=empty"]

    assert analyze(*flags) == 1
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
    flags = [f"--font.target={target.parent}", f"--font.reference={reference.parent}"]

    assert analyze(*flags, "--generate.charsets", "mine.txt") == 0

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


def test_lists_of_an_earlier_analysis_are_deleted(
    charsets: None,
    fonts: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, reference = fonts
    monkeypatch.chdir(tmp_path)
    lists = Path("outputs/demo/analyze/target/missing")
    renamed, configured = lists / "demo" / "old.txt", lists / "mine" / "keep.txt"
    for path in (renamed, configured):
        path.parent.mkdir(parents=True)
        path.write_text("一\n", encoding="utf-8")
    flags = [f"--font.target={target.parent}", f"--font.reference={reference.parent}"]

    assert analyze(*flags, "--generate.charsets", str(configured)) == 0

    assert not renamed.parent.exists()
    assert configured.is_file()
    assert (lists / "jp" / "joyo" / "all.txt").is_file()
