"""Tiny fonts built on the fly, so the repository needs no font file."""

import json
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from fakes import FakeFid, FakeLpips
from fontTools.cffLib import FDArrayIndex, FDSelect, FontDict
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from helpers import CHARACTERS, MISSING, run

from hanzigen import metrics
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
    """Turn a CFF font into one like the CJK fonts of Noto.

    Glyphs are numbered, with a font dictionary each.
    """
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
def vertical_of_target() -> bool:
    """Override with True to test a target font with vertical metrics."""
    return False


@pytest.fixture
def shared_of_target() -> bool:
    """Override with True: two characters of the target then use one glyph."""
    return False


def add_vertical_metrics(path: Path) -> None:
    """Every glyph is 1000 units high, with its origin at the ascender."""
    font = TTFont(path)
    vhea: Any = newTable("vhea")
    vhea.tableVersion = 0x00011000
    vhea.ascent, vhea.descent, vhea.lineGap = 500, -500, 0
    vhea.caretSlopeRise, vhea.caretSlopeRun, vhea.caretOffset = 0, 1, 0
    vhea.reserved1 = vhea.reserved2 = vhea.reserved3 = vhea.reserved4 = 0
    vhea.metricDataFormat = 0
    vhea.advanceHeightMax = vhea.numberOfVMetrics = 0
    vhea.minTopSideBearing = vhea.minBottomSideBearing = vhea.yMaxExtent = 0
    glyphs = font.getGlyphSet()
    vmtx: Any = newTable("vmtx")
    vmtx.metrics = {}
    for name in font.getGlyphOrder():
        pen = BoundsPen(glyphs)
        glyphs[name].draw(pen)
        top = ASCENDER - int(pen.bounds[3]) if pen.bounds else 0
        vmtx.metrics[name] = (UNITS_PER_EM, top)
    font["vhea"], font["vmtx"] = vhea, vmtx
    if "CFF " in font:
        vorg: Any = newTable("VORG")
        vorg.majorVersion, vorg.minorVersion = 1, 0
        vorg.defaultVertOriginY = ASCENDER
        vorg.VOriginRecords = {}
        font["VORG"] = vorg
    font.save(path)


def share_a_glyph(path: Path, codepoint: int, other: int) -> None:
    """Make `codepoint` use the glyph of `other`."""
    font = TTFont(path)
    name = (font.getBestCmap() or {})[other]
    for table in font["cmap"].tables:
        table.cmap[codepoint] = name
    font.save(path)


@pytest.fixture
def make_font(tmp_path: Path) -> MakeFont:
    """Build a font of rectangles, and return its file.

    `glyphs` maps code points to boxes (None for an empty glyph). `kind` is ttf,
    otf or cid; the file is in a folder named after it, or in `folder`.
    """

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


@pytest.fixture
def config(
    make_font: MakeFont,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    charsets: None,
    tiny_models: Path,
    outlines_of_target: str,
    volumes_of_target: int,
    vertical_of_target: bool,
    shared_of_target: bool,
) -> Path:
    """A config of tiny models and fonts, in the folder the test works in."""
    glyphs = {c: (100 + 20 * i, 0, 900, 800) for i, c in enumerate(CHARACTERS)}
    first = dict(list(glyphs.items())[: 6 if volumes_of_target == 2 else None])
    target = make_font(first, name="target", kind=outlines_of_target)
    if volumes_of_target == 2:
        rest = {c: box for c, box in glyphs.items() if c not in first}
        make_font(rest, name="target-2", folder="target")
    if vertical_of_target:
        add_vertical_metrics(target)
    if shared_of_target:
        share_a_glyph(target, CHARACTERS[1], CHARACTERS[0])
    stage = {"batch_size": 4, "epochs": 1, "precision": "32-true"}
    settings = {
        "font": {
            "target": str(target.parent),
            "reference": str(make_font(glyphs, name="reference").parent),
        },
        "data": {"image_size": 32},
        "hardware": {"num_workers": 0, "compile": False},  # no compiling in tests
        "vqvae": stage,
        "ldm": {"sample_steps": 2, **stage},
    }
    path = tmp_path / "demo.yaml"
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.chdir(tmp_path)
    # The real metrics download pretrained networks.
    monkeypatch.setattr(metrics, "LearnedPerceptualImagePatchSimilarity", FakeLpips)
    monkeypatch.setattr(metrics, "FrechetInceptionDistance", FakeFid)
    return path


@pytest.fixture
def trained(config: Path, make_font: MakeFont) -> Path:
    """`config` with both stages trained, asked for 一 to 十, 百 and 千."""
    glyphs = dict.fromkeys(
        [*CHARACTERS, ord(MISSING[0])], (100, 0, 900, 800)
    )  # before training: a font replaced afterwards is refused
    make_font(glyphs, name="reference")
    Path("chars.txt").write_text(
        "".join(f"{chr(c)}\n" for c in [*CHARACTERS, *map(ord, MISSING)]),
        encoding="utf-8",
    )
    settings = yaml.safe_load(config.read_text())
    settings["generate"] = {"charsets": ["chars.txt"], "sample_steps": 2}
    config.write_text(yaml.safe_dump(settings))
    assert run("train-vqvae", config) == 0
    assert run("train-ldm", config) == 0
    return config
