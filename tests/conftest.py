"""Tiny fonts built on the fly, so the repository needs no font file."""

import json
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from hanzigen.cli import app
from hanzigen.models import architecture

BUILT_IN_CHARSETS = Path(__file__).parent.parent / "data" / "charsets"
UNITS_PER_EM = 1000
ASCENDER = 880
DESCENDER = -120

Box = tuple[int, int, int, int]
MakeFont = Callable[..., Path]

# Small enough to train in seconds.
TINY_VQVAE = {
    "in_channels": 1,
    "out_channels": 1,
    "down_block_types": ["DownEncoderBlock2D"] * 2,
    "up_block_types": ["UpDecoderBlock2D"] * 2,
    "block_out_channels": [8, 16],
    "norm_num_groups": 8,
    "latent_channels": 2,
    "num_vq_embeddings": 8,
    "mid_block_add_attention": False,
}
TINY_UNET = {
    "down_block_types": ["DownBlock2D"] * 2,
    "up_block_types": ["UpBlock2D"] * 2,
    "block_out_channels": [8, 16],
    "norm_num_groups": 8,
    "layers_per_block": 1,
    "add_attention": False,
}


@pytest.fixture
def tiny_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the tiny architectures, from a folder a test can write to."""
    folder = tmp_path / "architectures"
    folder.mkdir()
    (folder / "vqvae.json").write_text(json.dumps(TINY_VQVAE))
    (folder / "ldm.json").write_text(json.dumps(TINY_UNET))
    monkeypatch.setattr(architecture, "ARCHITECTURES", folder)
    return folder


@pytest.fixture
def charsets(tmp_path: Path) -> None:
    """The built-in charsets, in a test that works in `tmp_path`."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "charsets").symlink_to(BUILT_IN_CHARSETS)


@pytest.fixture(autouse=True)
def any_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests work in folders of their own, not in the project folder."""
    monkeypatch.setattr(app, "in_project_dir", lambda: True)


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing reference font is downloaded by itself: not in a test."""

    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("a test tried to download something")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def box_glyph(box: Box | None):
    pen = TTGlyphPen(None)
    if box is not None:
        x_min, y_min, x_max, y_max = box
        pen.moveTo((x_min, y_min))
        pen.lineTo((x_min, y_max))
        pen.lineTo((x_max, y_max))
        pen.lineTo((x_max, y_min))
        pen.closePath()
    return pen.glyph()


@pytest.fixture
def make_font(tmp_path: Path) -> MakeFont:
    """Build a TTF mapping code points to rectangles (None for an empty glyph)."""

    def make(glyphs: dict[int, Box | None], name: str = "test") -> Path:
        names = {codepoint: f"uni{codepoint:04X}" for codepoint in glyphs}
        order = [".notdef", *names.values()]

        builder = FontBuilder(UNITS_PER_EM, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(names)
        outlines = {names[c]: box_glyph(box) for c, box in glyphs.items()}
        builder.setupGlyf({".notdef": box_glyph(None), **outlines})
        glyf = builder.font["glyf"]
        builder.setupHorizontalMetrics(
            {n: (UNITS_PER_EM, getattr(glyf[n], "xMin", 0)) for n in order}
        )
        builder.setupHorizontalHeader(ascent=ASCENDER, descent=DESCENDER)
        builder.setupNameTable({"familyName": name, "styleName": "Regular"})
        builder.setupOS2(sTypoAscender=ASCENDER, sTypoDescender=DESCENDER)
        builder.setupPost()

        path = tmp_path / f"{name}.ttf"
        builder.save(path)
        return path

    return make
