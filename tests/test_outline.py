"""The outlines traced from a grey image."""

import numpy as np

from hanzigen.inference.outline import Tracing, trace

OPTIONS = Tracing(
    threshold=128, speck_size=4, corner_angle=30, tolerance=0.25, min_line=12
)


def covered(x0: float, x1: float, size: int = 64) -> np.ndarray:
    """How much of each pixel the interval from x0 to x1 covers."""
    left = np.arange(size)
    return np.clip(np.minimum(left + 1, x1) - np.maximum(left, x0), 0, 1)


def test_a_rectangle_becomes_four_lines_placed_by_the_grey() -> None:
    ink = np.outer(covered(20.3, 44.7), covered(10.6, 50.2))

    (_, segments), *rest = trace(255 * (1 - ink), OPTIONS)

    assert not rest
    assert [len(segment) for segment in segments] == [1, 1, 1, 1]
    corners = np.array([segment[0] for segment in segments])
    assert np.allclose(corners.min(axis=0), (10.6, 20.3), atol=0.15)
    assert np.allclose(corners.max(axis=0), (50.2, 44.7), atol=0.15)


def test_a_circle_becomes_a_few_curves() -> None:
    y, x = np.mgrid[0:64, 0:64] + 0.5
    ink = np.clip(20 - np.hypot(x - 32, y - 32) + 0.5, 0, 1)

    ((_, segments),) = trace(255 * (1 - ink), OPTIONS)

    assert all(len(segment) == 3 for segment in segments)
    assert len(segments) <= 8
    for segment in segments:
        radius = np.linalg.norm(segment[-1] - 32)
        assert abs(radius - 20) < 0.5


def test_specks_are_dropped() -> None:
    ink = np.outer(covered(10, 12), covered(10, 12))

    assert trace(255 * (1 - ink), OPTIONS) == []
