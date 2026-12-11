import pickle

import numpy as np
import pytest
from conftest import MakeFont

from hanzigen.fonts.render import GlyphRenderer
from hanzigen.fonts.stack import FontStack

# The em box of the test fonts spans x 0..1000 and y -120..880; its middle is
# (500, 380). With padding 0.25 the canvas is 1500 units wide, so 150 px means
# 10 units per pixel.
FULL_EM = (0, -120, 1000, 880)
SIZE = 150
PADDING = 0.25


def renderer(make_font: MakeFont, glyphs, **kwargs) -> GlyphRenderer:
    return GlyphRenderer(
        FontStack(make_font(glyphs)), img_size=SIZE, padding=PADDING, **kwargs
    )


def ink_box(image: np.ndarray) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the inked pixels."""
    rows, columns = np.nonzero(image > 0.5)
    return columns.min(), rows.min(), columns.max() + 1, rows.max() + 1


def test_em_box_is_centred_with_padding(make_font: MakeFont) -> None:
    image = renderer(make_font, {0x4E00: FULL_EM}).render(0x4E00)

    assert image is not None
    assert image.shape == (SIZE, SIZE)
    assert ink_box(image) == (25, 25, 125, 125)


def test_relative_size_and_position_are_kept(make_font: MakeFont) -> None:
    # A small mark in the upper left of the em box stays small and up there.
    image = renderer(make_font, {0x4E36: (100, 580, 300, 780)}).render(0x4E36)

    assert image is not None
    assert ink_box(image) == (35, 35, 55, 55)


def test_vertical_center_override(make_font: MakeFont) -> None:
    default = renderer(make_font, {0x4E00: FULL_EM}).render(0x4E00)
    raised = renderer(make_font, {0x4E00: FULL_EM}, vertical_center=480).render(0x4E00)

    assert default is not None
    assert raised is not None
    # Centring on a higher point moves the glyph down by 100 units = 10 px.
    assert ink_box(raised)[1] == ink_box(default)[1] + 10


def test_transform_is_invertible(make_font: MakeFont) -> None:
    r = renderer(make_font, {0x4E00: FULL_EM})
    glyph = r.fonts.glyph(0x4E00)
    assert glyph is not None
    transform = r.transform(glyph)

    pixel = transform.transformPoint((123, 456))

    assert transform.inverse().transformPoint(pixel) == pytest.approx((123, 456))


@pytest.mark.parametrize(
    ("box", "padding"),
    [
        (FULL_EM, 0.0),
        ((-100, -120, 1000, 880), 0.1),  # 10% past the left edge
        ((0, -120, 1000, 1180), 0.3),  # 30% past the top
    ],
)
def test_required_padding(make_font: MakeFont, box, padding: float) -> None:
    r = renderer(make_font, {0x4E00: box})
    glyph = r.fonts.glyph(0x4E00)
    assert glyph is not None

    assert r.required_padding(glyph) == pytest.approx(padding)


def test_find_clipped(make_font: MakeFont) -> None:
    wide = (-200, -120, 1000, 880)  # sticks out 20% on the left
    glyphs = {0x4E00: FULL_EM, 0x4E8C: wide, 0x4E09: None}
    r = renderer(make_font, glyphs)  # padding 0.25 is enough

    assert r.find_clipped(glyphs) == ([], 0.2)

    r.padding = 0.1
    assert r.find_clipped(glyphs) == ([0x4E8C], 0.2)


def test_missing_and_empty_glyphs(make_font: MakeFont) -> None:
    r = renderer(make_font, {0x4E00: FULL_EM, 0x4E8C: None})

    assert r.render(0x4E8C) is None  # empty outline
    assert r.render(0x4E09) is None  # not in the font


def test_fonts_can_be_sent_to_a_worker(make_font: MakeFont) -> None:
    r = renderer(make_font, {0x4E00: FULL_EM})
    r.render(0x4E00)  # opens the font

    copy = pickle.loads(pickle.dumps(r))

    assert copy.render(0x4E00) is not None
