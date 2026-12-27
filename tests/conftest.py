"""Tiny fonts built on the fly, so the repository needs no font file."""

import json
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fontTools.cffLib import FDArrayIndex, FDSelect, FontDict
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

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
    draw_box(pen, box)
    return pen.glyph()


def box_charstring(box: Box | None):
    pen = T2CharStringPen(UNITS_PER_EM, None)
    draw_box(pen, box)
    return pen.getCharString()


def draw_box(pen, box: Box | None) -> None:
    if box is not None:
        x_min, y_min, x_max, y_max = box
        pen.moveTo((x_min, y_min))
        pen.lineTo((x_min, y_max))
        pen.lineTo((x_max, y_max))
        pen.lineTo((x_max, y_min))
        pen.closePath()


def make_cid_keyed(path: Path) -> None:
    """Turn a CFF font into one like the CJK fonts of Noto: glyphs are numbered,
    with a font dictionary each."""
    font = TTFont(path)
    cff: Any = font["CFF "].cff
    top = cff[cff.fontNames[0]]
    order = font.getGlyphOrder()
    renamed = [".notdef", *(f"cid{n:05d}" for n in range(100, 99 + len(order)))]
    slots = [top.CharStrings.charStrings[name] for name in order]
    mapped = font.getBestCmap() or {}
    cmap = {c: renamed[order.index(n)] for c, n in mapped.items()}
    metrics = {renamed[i]: font["hmtx"][name] for i, name in enumerate(order)}

    dictionary: Any = FontDict()
    dictionary.Private = top.Private
    dictionary.FontName = "test"
    fonts: Any = FDArrayIndex()
    fonts.strings, fonts.GlobalSubrs = cff.strings, cff.GlobalSubrs
    fonts.append(dictionary)
    select = FDSelect()
    select.gidArray = [0] * len(order)
    top.ROS = ("Adobe", "Identity", 0)
    top.FDArray, top.FDSelect, top.CIDCount = fonts, select, 100 + len(order)
    # A CID-keyed font has neither of these at the top.
    for key in ("Private", "Encoding"):
        top.rawDict.pop(key, None)
        top.__dict__.pop(key, None)
    top.charset = renamed
    top.CharStrings.charStrings = dict(zip(renamed, slots, strict=True))
    top.CharStrings.fdArray, top.CharStrings.fdSelect = fonts, select
    font.setGlyphOrder(renamed)
    font["hmtx"].metrics = metrics
    for table in font["cmap"].tables:
        table.cmap = dict(cmap)
    font.save(path)


@pytest.fixture
def outlines_of_target() -> str:
    """`ttf`, `otf` or `cid`: override to test the other kinds of target font."""
    return "ttf"


@pytest.fixture
def volumes_of_target() -> int:
    """Override with 2 to test a target font in two files."""
    return 1


@pytest.fixture
def make_font(tmp_path: Path) -> MakeFont:
    """Build a font mapping code points to rectangles (None for an empty glyph):
    a TTF, an OTF, or a CID-keyed OTF. It is the file returned, in a folder named
    after it, or in `folder`."""

    def make(
        glyphs: dict[int, Box | None],
        name: str = "test",
        kind: str = "ttf",
        folder: str | None = None,
    ) -> Path:
        ttf = kind == "ttf"
        names = {codepoint: f"uni{codepoint:04X}" for codepoint in glyphs}
        order = [".notdef", *names.values()]

        builder = FontBuilder(UNITS_PER_EM, isTTF=ttf)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(names)
        boxes = {".notdef": None} | {names[c]: box for c, box in glyphs.items()}
        if ttf:
            builder.setupGlyf({n: box_glyph(box) for n, box in boxes.items()})
        else:
            charstrings = {n: box_charstring(box) for n, box in boxes.items()}
            builder.setupCFF(name, {}, charstrings, {})
        builder.setupHorizontalMetrics(
            {n: (UNITS_PER_EM, box[0] if box else 0) for n, box in boxes.items()}
        )
        builder.setupHorizontalHeader(ascent=ASCENDER, descent=DESCENDER)
        builder.setupNameTable({"familyName": name, "styleName": "Regular"})
        builder.setupOS2(sTypoAscender=ASCENDER, sTypoDescender=DESCENDER)
        builder.setupPost()

        path = tmp_path / (folder or name) / f"{name}.{'ttf' if ttf else 'otf'}"
        path.parent.mkdir(exist_ok=True)
        builder.save(path)
        if kind == "cid":
            make_cid_keyed(path)
        return path

    return make
