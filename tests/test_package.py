"""`vectorize` and `package` on glyphs drawn by the tiny models."""

import os
import shutil
from collections import Counter
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import ControlBoundsPen
from fontTools.ttLib import TTFont
from helpers import CHARACTERS, drawn, run

from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack
from hanzigen.package import naming, volumes
from hanzigen.package.license import declared_names
from hanzigen.vectorize import run as vectorize

SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
<path d="M8,8 L24,8 L24,24 L8,24 Z M12,12 L12,20 L20,20 L20,12 Z"/>
</svg>"""
FONT = Path("outputs/demo/package/my-font.ttf")


@pytest.fixture
def outlines(trained: Path) -> Path:
    """A generated glyph replaced by a known outline: a square with a hole."""
    assert run("generate", trained) == 0
    assert run("vectorize", trained) == 0
    Path("outputs/demo/vectorize/U+767E.svg").write_text(SVG)
    return trained


def test_every_drawn_glyph_gets_an_outline(trained: Path) -> None:
    assert run("generate", trained) == 0
    assert run("vectorize", trained) == 0

    svgs = sorted(p.stem for p in Path("outputs/demo/vectorize").glob("*.svg"))
    assert svgs == [name.removesuffix(".png") for name in drawn()]


def test_worker_processes_trace_the_same_outlines(trained: Path) -> None:
    svg = Path("outputs/demo/vectorize/U+767E.svg")
    assert run("generate", trained) == 0
    assert run("vectorize", trained) == 0
    alone = svg.read_text()
    svg.unlink()

    assert run("vectorize", trained, "--hardware.num-workers", "2") == 0

    assert svg.read_text() == alone


def test_the_missing_glyph_lands_where_it_was_drawn(outlines: Path) -> None:
    target = next(Path().rglob("target*.ttf"))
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
    assert packaged["name"].getDebugName(1) == "my-font"


@pytest.mark.parametrize("outlines_of_target", ["otf", "cid"])
def test_an_otf_stays_an_otf(outlines: Path, outlines_of_target: str) -> None:
    target = next(Path().rglob("target*.otf"))

    assert run("package", outlines) == 0

    packaged = TTFont(FONT.with_suffix(".otf"))
    assert "CFF " in packaged
    assert "glyf" not in packaged
    assert packaged["maxp"].numGlyphs == TTFont(target)["maxp"].numGlyphs + 1
    top = packaged["CFF "].cff.topDictIndex[0]
    assert top.FullName == "my-font"
    assert hasattr(top, "ROS") == (outlines_of_target == "cid")
    renderer = GlyphRenderer(FontStack(FONT.with_suffix(".otf")), 32, 0.10)
    image = renderer.render(ord("百"))
    assert image is not None
    assert image[10, 10] > 0.9  # ink
    assert image[16, 16] < 0.1  # the hole
    assert image[4, 4] < 0.1  # outside


@pytest.mark.parametrize("outlines_of_target", ["otf", "cid"])
def test_more_fonts_of_an_otf(outlines: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svg = Path("outputs/demo/vectorize")
    shutil.copy(svg / "U+767E.svg", svg / "U+20000.svg")
    glyphs = TTFont(next(Path().rglob("target*.otf")))["maxp"].numGlyphs
    monkeypatch.setattr(volumes, "MAX_GLYPHS", glyphs + 1)

    assert run("package", outlines) == 0

    later = TTFont(FONT.with_name("my-font-2.otf"))
    assert sorted(later.getBestCmap() or {}) == [0x20000]
    assert FontStack(FONT.with_name("my-font-2.otf")).glyph(0x20000) is not None


def test_a_folder_of_weights_is_refused(
    config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = next(Path().rglob("target*.ttf"))
    Path("family").mkdir()
    for weight in ("Black", "Regular"):
        shutil.copy(target, Path("family") / f"a-{weight}.ttf")

    assert run("train-vqvae", config, "--font.target", "family") == 1
    error = capsys.readouterr().err
    assert "variants of one font" in error
    assert "a-Black.ttf and a-Regular.ttf" in error


@pytest.mark.parametrize("volumes_of_target", [2])
def test_a_font_of_two_volumes_stays_two(outlines: Path) -> None:
    before = {path: path.read_bytes() for path in Path("target").iterdir()}

    assert run("package", outlines) == 0

    first = TTFont(FONT)
    second = TTFont(FONT.with_name("my-font-2.ttf"))
    mapped = [set(font.getBestCmap() or {}) for font in (first, second)]
    assert mapped[0] | mapped[1] == {*CHARACTERS, ord("百")}
    assert ord("百") in mapped[0]  # the volume with the most of its plane
    assert second["name"].getDebugName(1) == "my-font 2"
    assert {path: path.read_bytes() for path in Path("target").iterdir()} == before


def test_characters_that_do_not_fit_go_into_more_fonts(
    outlines: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svg = Path("outputs/demo/vectorize")
    shutil.copy(svg / "U+767E.svg", svg / "U+5343.svg")
    shutil.copy(svg / "U+767E.svg", svg / "U+20000.svg")
    glyphs = TTFont(next(Path().rglob("target*.ttf")))["maxp"].numGlyphs
    monkeypatch.setattr(volumes, "MAX_GLYPHS", glyphs + 1)

    assert run("package", outlines) == 0

    first = TTFont(FONT).getBestCmap() or {}
    later = [
        TTFont(FONT.with_name(f"my-font-{n}.ttf")).getBestCmap() or {} for n in (2, 3)
    ]
    assert 0x5343 in first
    assert 0x767E not in first
    assert [sorted(cmap) for cmap in later] == [[0x767E], [0x20000]]


def test_every_outline_is_packaged_whatever_the_charset(
    outlines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    svg = Path("outputs/demo/vectorize")
    shutil.copy(svg / "U+767E.svg", svg / "U+4E07.svg")  # drawn for an earlier list

    assert run("package", outlines) == 0

    cmap = TTFont(FONT).getBestCmap() or {}
    assert 0x767E in cmap
    assert 0x4E07 in cmap
    assert "1 outline without a glyph image" in capsys.readouterr().out


def test_glyphs_drawn_again_must_be_traced_first(
    outlines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    png = Path("outputs/demo/generate/U+767E.png")
    later = Path("outputs/demo/vectorize/U+767E.svg").stat().st_mtime_ns + 10**9
    os.utime(png, ns=(later, later))

    assert run("package", outlines) == 1
    assert "next: uv run hanzigen vectorize --config" in capsys.readouterr().err
    assert not FONT.exists()

    assert run("vectorize", outlines) == 0
    os.utime(Path("outputs/demo/vectorize/U+767E.svg"), ns=(later, later))
    assert run("package", outlines) == 0


def test_a_tracing_stopped_halfway_is_done_again(
    outlines: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def stop(*_: object) -> None:
        raise RuntimeError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(vectorize, "_trace", stop)
        assert run("vectorize", outlines, "--vectorize.tolerance-px", "1.0") == 1

    assert run("package", outlines) == 1
    assert "vectorize did not finish" in capsys.readouterr().err
    assert run("vectorize", outlines) == 0  # the settings of before
    assert "1 to trace" in capsys.readouterr().out


def test_the_license_goes_with_the_font(outlines: Path) -> None:
    target = next(Path().rglob("target*.ttf"))
    target.with_name("OFL.txt").write_text("Copyright 2020 Someone\n", "utf-8")

    assert run("package", outlines) == 0

    assert FONT.with_name("OFL.txt").read_text("utf-8") == "Copyright 2020 Someone\n"


def test_a_reserved_font_name_is_refused(
    outlines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = next(Path().rglob("target*.ttf"))
    target.with_name("OFL.txt").write_text(
        "Copyright 2020 Someone, with Reserved Font\nName 'Source'.\n", "utf-8"
    )

    assert run("package", outlines, "--package.family-name", "My Source Sans") == 1
    assert "Reserved Font Name" in capsys.readouterr().err
    assert not Path("outputs/demo/package").exists()
    assert run("build", outlines, "--package.family-name", "source-han") == 1


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("with Reserved Font Name 'Source'. Source is a trademark", ["Source"]),
        ('with Reserved Font Names "Foo" and "Bar Baz".', ["Foo", "Bar Baz"]),
        ("with Reserved Font Name Gentium.", ["Gentium"]),
        ("with Reserved Font Name <Reserved Font Name>.", []),
        ('"Reserved Font Name" refers to any names specified as such', []),
        ("may use the Reserved Font Name(s) unless", []),
    ],
)
def test_reserved_names_are_read_from_their_declaration(
    text: str, names: list[str]
) -> None:
    assert declared_names(text) == names


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            {1: "Old", 2: "Regular", 4: "Old Regular", 6: "Old-Regular"},
            {1: "New Name", 2: "Regular", 4: "New Name", 6: "NewName-Regular"},
        ),
        (
            {1: "Old Light", 2: "Regular", 4: "Old Light", 16: "Old", 17: "Light"},
            {1: "New Name Light", 4: "New Name Light", 16: "New Name", 17: "Light"},
        ),
    ],
)
def test_the_new_name_keeps_the_style(
    before: dict[int, str], after: dict[int, str]
) -> None:
    builder = FontBuilder(1000, isTTF=True)
    builder.setupNameTable({"familyName": "x", "styleName": "Regular"})
    names = builder.font["name"]
    names.names = []
    for name_id, text in before.items():
        names.setName(text, name_id, 3, 1, 0x409)

    naming.rename(builder.font, "New Name", 1)

    assert {name_id: names.getDebugName(name_id) for name_id in after} == after


def test_glyphs_of_another_model_are_not_packaged(
    outlines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # As after training again under the same name.
    record = Path("outputs/demo/generate/model.json")
    record.write_text(
        record.read_text().replace('"unet_sha256": "', '"unet_sha256": "0')
    )

    assert run("package", outlines) == 1
    assert "drawn by another model" in capsys.readouterr().err
    assert run("generate", outlines) == 1
    assert not FONT.exists()


def a_volume(room: int, plane: int = 0, mapped: tuple[int, ...] = ()):
    han = Counter({plane: 100})
    return volumes.Volume(Path("a.ttf"), room, han, frozenset(mapped))


def added(codepoints: list[int], *files) -> list[list[int]]:
    filled = volumes.distribute(codepoints, list(files), later_room=10)
    return [font.added for font in filled]


def test_one_font_when_everything_fits() -> None:
    assert added([1, 2, 0x20000], a_volume(10)) == [[1, 2, 0x20000]]


def test_planes_are_kept_apart_when_they_do_not_fit() -> None:
    codepoints = [1, 2, 3, 0x20000, 0x20001, 0x30000]

    assert added(codepoints, a_volume(2)) == [
        [1, 2],
        [3],
        [0x20000, 0x20001],
        [0x30000],
    ]


def test_a_character_joins_the_volume_of_its_plane() -> None:
    files = a_volume(10), a_volume(10, plane=2)

    assert added([1, 0x20000, 0x30000], *files) == [[1, 0x30000], [0x20000]]


def test_a_character_mapped_without_ink_stays_in_its_file() -> None:
    files = a_volume(10), a_volume(10, plane=2, mapped=(1,))

    assert added([1, 2], *files) == [[2], [1]]


def test_the_family_name_can_be_chosen(outlines: Path) -> None:
    assert run("package", outlines, "--package.family-name", "補字 黑體") == 0

    names = TTFont(FONT.with_name("補字 黑體.ttf"))["name"]
    assert names.getDebugName(1) == "補字 黑體"
    assert str(names.getDebugName(6)).isascii()


def test_build_goes_from_nothing_to_a_font(
    trained: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Path("outputs").rename("trained-before")

    assert run("build", trained) == 0
    assert FONT.is_file()
    assert Path("outputs/demo/evaluate/metrics.json").is_file()

    assert run("build", trained) == 0  # again: everything is skipped or rebuilt
    output = capsys.readouterr().out
    assert "already trained" in output
    assert "already scored" in output
    assert "0 to draw" in output


def test_build_refuses_a_font_it_could_not_package_before_training(
    config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = next(Path().rglob("target*.ttf"))
    two = Path("two")
    two.mkdir()
    shutil.copy(target, two / "a.ttf")
    shutil.copy(target, two / "b.ttf")

    assert run("build", config, "--font.target", "two") == 1
    assert "variants of one font" in capsys.readouterr().err
    assert not Path("outputs").exists()


def test_changed_tracing_settings_trace_again(
    trained: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run("generate", trained) == 0
    assert run("vectorize", trained) == 0
    assert run("vectorize", trained) == 0
    assert "0 to trace" in capsys.readouterr().out

    assert run("vectorize", trained, "--vectorize.tolerance-px", "1.0") == 0
    assert "1 to trace" in capsys.readouterr().out


def render(codepoint: int, font: Path = FONT) -> np.ndarray:
    image = GlyphRenderer(FontStack(font), 32, 0.10).render(codepoint)
    assert image is not None
    return image


def has_hole(image: np.ndarray) -> bool:
    """The square with a hole of `SVG`."""
    return bool(image[10, 10] > 0.9 and image[16, 16] < 0.1)


def replace(config: Path, *codepoints: int) -> int:
    """Package with the outline of `SVG` for `codepoints`, which the font has."""
    for codepoint in codepoints:
        Path(f"outputs/demo/vectorize/U+{codepoint:04X}.svg").write_text(SVG)
    return run("package", config, "--package.replace-existing")


@pytest.mark.parametrize("outlines_of_target", ["ttf", "otf", "cid"])
def test_glyphs_the_font_has_are_replaced_only_when_asked(
    outlines: Path, outlines_of_target: str, capsys: pytest.CaptureFixture[str]
) -> None:
    suffix = ".ttf" if outlines_of_target == "ttf" else ".otf"
    packaged = FONT.with_suffix(suffix)
    target = next(Path().rglob(f"target*{suffix}"))
    Path("outputs/demo/vectorize/U+4E00.svg").write_text(SVG)

    assert run("package", outlines) == 0
    assert not has_hole(render(ord("一"), packaged))
    assert "1 outline skipped" in capsys.readouterr().out

    assert replace(outlines, ord("一")) == 0

    assert "1 character added, 1 replaced" in capsys.readouterr().out
    assert has_hole(render(ord("一"), packaged))
    assert not has_hole(render(ord("二"), packaged))
    original, new = TTFont(target), TTFont(packaged)
    # Drawn over: only the missing character takes a glyph.
    assert new["maxp"].numGlyphs == original["maxp"].numGlyphs + 1
    name = (original.getBestCmap() or {})[ord("一")]
    assert (new.getBestCmap() or {})[ord("一")] == name
    assert new["hmtx"][name][0] == original["hmtx"][name][0]


def test_an_empty_outline_replaces_nothing(
    outlines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = render(ord("一"), next(Path().rglob("target*.ttf")))
    svg = Path("outputs/demo/vectorize/U+4E00.svg")
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"><path d=""/></svg>')

    assert run("package", outlines, "--package.replace-existing") == 0

    printed = capsys.readouterr().out
    assert "the new outline is empty (一)" in printed
    assert "1 character added, 0 replaced" in printed
    assert np.array_equal(render(ord("一")), before)


@pytest.mark.parametrize("shared_of_target", [True])
def test_a_shared_glyph_is_left_to_the_other_character(outlines: Path) -> None:
    target = next(Path().rglob("target*.ttf"))

    assert replace(outlines, ord("一")) == 0

    assert has_hole(render(ord("一")))
    assert not has_hole(render(ord("二")))
    # One more for the missing character, one for the one that shared.
    assert TTFont(FONT)["maxp"].numGlyphs == TTFont(target)["maxp"].numGlyphs + 2


@pytest.mark.parametrize("shared_of_target", [True])
def test_a_full_font_keeps_a_shared_glyph(
    outlines: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    glyphs = TTFont(next(Path().rglob("target*.ttf")))["maxp"].numGlyphs
    monkeypatch.setattr(volumes, "MAX_GLYPHS", glyphs)

    assert replace(outlines, ord("一"), ord("三")) == 0

    assert "there is no room for another (一)" in capsys.readouterr().out
    assert not has_hole(render(ord("一")))
    assert has_hole(render(ord("三")))  # its own glyph takes no room


@pytest.mark.parametrize("vertical_of_target", [True])
@pytest.mark.parametrize("outlines_of_target", ["ttf", "otf", "cid"])
def test_vertical_metrics(outlines: Path, outlines_of_target: str) -> None:
    """New glyphs get the common ones, a replaced glyph keeps its own."""
    suffix = ".ttf" if outlines_of_target == "ttf" else ".otf"
    packaged = FONT.with_suffix(suffix)

    assert run("package", outlines, "--package.replace-existing") == 0
    assert replace(outlines, ord("一")) == 0

    font = TTFont(packaged)
    for character in "百一":
        name = (font.getBestCmap() or {})[ord(character)]
        pen = ControlBoundsPen(font.getGlyphSet())
        font.getGlyphSet()[name].draw(pen)
        height, top = font["vmtx"][name]
        assert height == 1000
        # The origin, above the highest point by the top side bearing.
        assert top + cast("tuple", pen.bounds)[3] == pytest.approx(880, abs=1)
