"""`vectorize` and `package` on glyphs drawn by the tiny models."""

import shutil
from pathlib import Path

import pytest
from fontTools.ttLib import TTFont
from test_generate import drawn, trained  # noqa: F401  (fixture)
from test_training import config, run  # noqa: F401  (fixture)

from hanzigen.cli import main
from hanzigen.config import load_config
from hanzigen.fonts import package
from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack

SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
<path d="M8,8 L24,8 L24,24 L8,24 Z M12,12 L12,20 L20,20 L20,12 Z"/>
</svg>"""
FONT = Path("outputs/demo/fonts/target-HanziGen.ttf")


@pytest.fixture
def outlines(trained: Path) -> Path:  # noqa: F811
    """A generated glyph replaced by a known outline: a square with a hole."""
    assert run("generate", trained) == 0
    assert run("vectorize", trained) == 0
    Path("outputs/demo/glyphs/svg/U+767E.svg").write_text(SVG)
    return trained


def test_every_drawn_glyph_gets_an_outline(trained: Path) -> None:  # noqa: F811
    assert run("generate", trained) == 0
    assert run("vectorize", trained) == 0

    svgs = sorted(p.stem for p in Path("outputs/demo/glyphs/svg").iterdir())
    assert svgs == [name.removesuffix(".png") for name in drawn()]


def test_the_missing_glyph_lands_where_it_was_drawn(outlines: Path) -> None:
    target = next(Path(".").rglob("target*.ttf"))
    before = target.read_bytes()

    assert run("package", outlines) == 0

    assert target.read_bytes() == before
    renderer = GlyphRenderer(FontStack(FONT), 32, 0.10)
    image = renderer.render(ord("百"))
    assert image is not None
    assert image[10, 10] > 0.9  # ink
    assert image[16, 16] < 0.1  # the hole
    assert image[4, 4] < 0.1  # outside
    original, packaged = TTFont(target), TTFont(FONT)
    assert packaged["maxp"].numGlyphs == original["maxp"].numGlyphs + 1
    assert str(packaged["name"].getDebugName(1)).endswith("HanziGen")


def test_characters_that_do_not_fit_go_into_more_fonts(
    outlines: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svg = Path("outputs/demo/glyphs/svg")
    shutil.copy(svg / "U+767E.svg", svg / "U+5343.svg")
    shutil.copy(svg / "U+767E.svg", svg / "U+20000.svg")
    glyphs = TTFont(next(Path(".").rglob("target*.ttf")))["maxp"].numGlyphs
    monkeypatch.setattr(package, "MAX_GLYPHS", glyphs + 1)
    Path("more.txt").write_text("百\n千\n\U00020000\n", encoding="utf-8")

    assert run("package", outlines, "--generate.charset", "more.txt") == 0

    first = TTFont(FONT).getBestCmap() or {}
    later = [
        TTFont(FONT.with_name(f"target-HanziGen-{n}.ttf")).getBestCmap() or {}
        for n in (2, 3)
    ]
    assert 0x5343 in first and 0x767E not in first  # the target is full
    assert [sorted(cmap) for cmap in later] == [[0x767E], [0x20000]]


def test_glyphs_outside_the_charset_are_left_out(
    outlines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    svg = Path("outputs/demo/glyphs/svg")
    shutil.copy(svg / "U+767E.svg", svg / "U+4E07.svg")  # drawn for an earlier list

    assert run("package", outlines) == 0

    cmap = TTFont(FONT).getBestCmap() or {}
    assert 0x767E in cmap and 0x4E07 not in cmap
    assert "1 outlines left out" in capsys.readouterr().out


def test_glyphs_of_another_model_are_not_packaged(
    outlines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # As after training again under the same name.
    record = Path("outputs/demo/glyphs/generation.json")
    record.write_text(
        record.read_text().replace('"unet_sha256": "', '"unet_sha256": "0')
    )

    assert run("package", outlines) == 1
    assert "drawn by another model" in capsys.readouterr().err
    assert run("generate", outlines) == 1
    assert not FONT.exists()


def test_one_font_when_everything_fits() -> None:
    assert package._split([1, 2, 0x20000], room=10, later_room=10) == [[1, 2, 0x20000]]


def test_planes_are_kept_apart_when_they_do_not_fit() -> None:
    codepoints = [1, 2, 3, 0x20000, 0x20001, 0x30000]

    volumes = package._split(codepoints, room=2, later_room=10)

    assert volumes == [[1, 2], [3], [0x20000, 0x20001], [0x30000]]


def test_the_family_name_can_be_chosen(outlines: Path) -> None:
    assert run("package", outlines, "--package.family-name", "補字 黑體") == 0

    names = TTFont(FONT)["name"]
    assert names.getDebugName(1) == "補字 黑體"
    assert str(names.getDebugName(6)).isascii()


def test_run_goes_from_nothing_to_a_font(
    trained: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    Path("outputs").rename("trained-before")

    assert run("run", trained) == 0
    assert FONT.is_file()

    assert run("run", trained) == 0  # again: everything is skipped or rebuilt
    output = capsys.readouterr().out
    assert "already trained" in output
    assert "0 glyphs to draw" in output


def test_run_refuses_a_font_it_could_not_package_before_training(
    config: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = next(Path(".").rglob("target*.ttf"))
    two = Path("two")
    two.mkdir()
    shutil.copy(target, two / "a.ttf")
    shutil.copy(target, two / "b.ttf")

    assert run("run", config, "--font.target", "two") == 1
    assert "one font file" in capsys.readouterr().err
    assert not Path("outputs").exists()


def test_init_writes_every_setting_for_the_font(
    config: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = next(Path(".").rglob("target*.ttf"))

    assert main(["init", str(target), "--name", "mine"]) == 0

    path = Path("configs/mine.yaml")
    written = load_config(path)
    assert written.name == "mine"
    assert written.font.target == target
    assert "# Glyph images used for training." in path.read_text(encoding="utf-8")
    assert not list(Path("configs").glob("*.json"))  # nothing but the config

    assert main(["init", str(target), "--name", "mine"]) == 1
    assert "already exists" in capsys.readouterr().err


def test_init_names_the_config_after_the_font(
    config: Path,  # noqa: F811
) -> None:
    target = next(Path(".").rglob("target*.ttf"))

    assert main(["init", str(target)]) == 0

    assert load_config(Path("configs/target.yaml")).name == "target"


def test_changed_tracing_settings_trace_again(
    trained: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run("generate", trained) == 0
    assert run("vectorize", trained) == 0
    assert run("vectorize", trained) == 0
    assert "0 glyphs to trace" in capsys.readouterr().out

    assert run("vectorize", trained, "--vectorize.tolerance-px", "1.0") == 0
    assert "1 glyphs to trace" in capsys.readouterr().out
