"""Turn a grey glyph image into outlines of straight lines and cubic curves.

The edge is taken where the image crosses the ink threshold, between pixels, so
the grey of an antialiased edge places it. Each contour is cut at its corners;
straight stretches become one line fitted through all their points, and the rest
is fitted with cubic Béziers (P. J. Schneider, "An algorithm for automatically
fitting digitized curves", Graphics Gems, 1990).

Coordinates are image pixels, y down, with (0, 0) the top left corner.
"""

from dataclasses import dataclass
from itertools import pairwise

import contourpy
import numpy as np

# Values that define the algorithm. Unlike the settings of `Tracing`, which
# trade size for fidelity, changing them across a wide range hardly changes the
# result on glyphs.
REACH = 4  # points on each side of a point that tell how sharply the contour turns
CORNER_ANGLE = 30  # turns of at least this many degrees are sharp corners
MIN_LINE = 12  # shortest stretch, in pixels, that can be a straight line
CHAMFER = 2.5  # sides shorter than this may be a corner cut off by antialiasing
ENDS = 2  # points ignored at each end of a stretch: a corner rounds them off
JOINT_LIMIT = 3  # a joint farther than this from its point is not trusted
FIT_PASSES = 4  # rounds of refitting a curve before it is split


@dataclass(frozen=True)
class Tracing:
    """What the user can judge from the picture: see `VectorizeConfig`."""

    threshold: int
    speck_size_px: float
    tolerance_px: float


# A segment is its points after the start: 1 for a line, 3 for a cubic curve.
Contour = tuple[np.ndarray, list[list[np.ndarray]]]


def trace(grey: np.ndarray, options: Tracing) -> list[Contour]:
    """The contours of the ink of `grey` (0 black, 255 white)."""
    padded = np.pad(grey.astype(float), 1, constant_values=255)
    contours = []
    for line in contourpy.contour_generator(z=padded).lines(options.threshold - 0.5):
        assert isinstance(line, np.ndarray)
        # Samples sit at pixel centres; one pixel of padding was added.
        points = line[:-1] - 0.5
        if len(points) < 4 or np.ptp(points, axis=0).max() < options.speck_size_px:
            continue
        contours.append(_fit(points, options))
    return contours


def _fit(points: np.ndarray, options: Tracing) -> Contour:
    """Outline of one closed contour."""
    turns = _turns(points)
    start = int(turns.argmax())  # a corner, if there is one, is not split
    points, turns = np.roll(points, -start, axis=0), np.roll(turns, -start)
    closed = np.concatenate([points, points[:1]])
    vertices = _simplify(closed, options.tolerance_px)
    pieces = _pieces(closed, turns, vertices, options)
    return _join(closed, turns, pieces, options)


def _turns(points: np.ndarray) -> np.ndarray:
    """At each point, the angle in degrees between coming in and going out."""
    before = points - np.roll(points, REACH, axis=0)
    after = np.roll(points, -REACH, axis=0) - points
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    return np.degrees(np.abs(np.arctan2(cross, (before * after).sum(axis=1))))


def _sharpest_turn_near(turns: np.ndarray, index: int) -> float:
    """The largest turn within two points of `index`."""
    return float(turns.take(range(index - 2, index + 3), mode="wrap").max())


def _simplify(points: np.ndarray, tolerance: float) -> list[int]:
    """Douglas-Peucker: indices of the vertices of a polygon that stays within
    `tolerance` of a closed contour (first point repeated at the end)."""
    keep = {0, len(points) - 1}
    far = int(np.linalg.norm(points - points[0], axis=1).argmax())
    keep.add(far)
    stack = [(0, far), (far, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        distance = _distance_to_line(points[i + 1 : j], points[i], points[j])
        k = int(distance.argmax())
        if distance[k] > tolerance:
            middle = i + 1 + k
            keep.add(middle)
            stack += [(i, middle), (middle, j)]
    return sorted(keep)


def _distance_to_line(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = b - a
    length = np.linalg.norm(direction)
    if length == 0:
        return np.linalg.norm(points - a, axis=1)
    offset = points - a
    return np.abs(direction[0] * offset[:, 1] - direction[1] * offset[:, 0]) / length


def _line_through(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares line: a point on it and its unit direction."""
    centre = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - centre, full_matrices=False)
    direction = axes[0]
    if direction @ (points[-1] - points[0]) < 0:
        direction = -direction
    return centre, direction


def _inner(points: np.ndarray) -> np.ndarray:
    """Without the ends, which antialiasing rounds off at a corner."""
    return points[ENDS:-ENDS] if len(points) > 4 * ENDS else points


def _is_straight(points: np.ndarray, options: Tracing) -> bool:
    length = np.linalg.norm(points[-1] - points[0])
    if length < MIN_LINE:
        return False
    inner = _inner(points)
    centre, direction = _line_through(inner)
    offset = inner - centre
    across = direction[0] * offset[:, 1] - direction[1] * offset[:, 0]
    if np.abs(across).max() > options.tolerance_px:
        return False
    # A gentle arc is also close to a line, but bends to one side in the middle.
    third = len(across) // 3
    if third < 2:
        return True
    bend = across[third:-third].mean() - np.r_[across[:third], across[-third:]].mean()
    return abs(bend) < options.tolerance_px / 3


@dataclass
class _Piece:
    start: int
    end: int
    straight: bool


def _pieces(
    points: np.ndarray, turns: np.ndarray, vertices: list[int], options: Tracing
) -> list[_Piece]:
    """Cut the contour into straight stretches and curved ones."""

    def corner(index: int) -> bool:
        return _sharpest_turn_near(turns, index) >= CORNER_ANGLE

    pieces: list[_Piece] = []
    for i, j in pairwise(vertices):
        straight = _is_straight(points[i : j + 1], options)
        previous = pieces[-1] if pieces else None
        if previous and not corner(i):
            if not straight and not previous.straight:
                previous.end = j
                continue
            if straight and previous.straight:
                joined = points[previous.start : j + 1]
                if _is_straight(joined, options):
                    previous.end = j
                    continue
        # A short side that runs into a corner is a side, not a curve.
        short = not straight and corner(i) and corner(j)
        short = short and bool(
            _distance_to_line(points[i : j + 1], points[i], points[j]).max()
            <= options.tolerance_px
        )
        pieces.append(_Piece(i, j, straight or short))
    return _without_chamfers(points, pieces)


def _without_chamfers(points: np.ndarray, pieces: list[_Piece]) -> list[_Piece]:
    """Antialiasing cuts a sharp corner off with tiny sides. Where they lie
    between two straight stretches, leave them out: the lines then meet."""
    long = [
        k
        for k, p in enumerate(pieces)
        if np.linalg.norm(points[p.end] - points[p.start]) >= CHAMFER
    ]
    if len(long) < 3:
        return pieces
    keep = []
    for k, piece in enumerate(pieces):
        after = next((i for i in long if i >= k), long[0])
        before = next((i for i in reversed(long) if i <= k), long[-1])
        chamfer = (
            k not in long
            and pieces[before].straight
            and pieces[after].straight
            and _near_the_meeting(points, pieces[before], pieces[after], piece)
        )
        if not chamfer:
            keep.append(piece)
    return keep


def _near_the_meeting(
    points: np.ndarray, first: _Piece, second: _Piece, small: _Piece
) -> bool:
    """Whether `small` lies where the lines of its neighbours cross: anything
    farther away is a real detail of the shape."""
    lines = [
        _line_through(_inner(points[p.start : p.end + 1])) for p in (first, second)
    ]
    crossing = _crossing(*lines)
    if crossing is None:
        return False
    own = points[small.start : small.end + 1]
    return bool(np.linalg.norm(own - crossing, axis=1).max() < CHAMFER)


def _crossing(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]
) -> np.ndarray | None:
    (c1, d1), (c2, d2) = first, second
    denominator = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denominator) <= 0.05:  # nearly parallel
        return None
    gap = c2 - c1
    return c1 + (gap[0] * d2[1] - gap[1] * d2[0]) / denominator * d1


def _join(
    points: np.ndarray, turns: np.ndarray, pieces: list[_Piece], options: Tracing
) -> Contour:
    """Place the joints between the pieces and fit each one."""
    lines = [
        _line_through(_inner(points[p.start : p.end + 1])) if p.straight else None
        for p in pieces
    ]
    joints = []
    for index, piece in enumerate(pieces):
        here, previous = points[piece.start], lines[index - 1]
        line = lines[index]
        joint = here
        if line and previous:
            crossing = _crossing(previous, line)
            if crossing is None:
                centre, direction = previous
                joint = centre + ((here - centre) @ direction) * direction
            else:
                joint = crossing
        elif one := line or previous:
            centre, direction = one
            joint = centre + ((here - centre) @ direction) * direction
        joints.append(joint if np.linalg.norm(joint - here) < JOINT_LIMIT else here)

    segments: list[list[np.ndarray]] = []
    for index, piece in enumerate(pieces):
        following = (index + 1) % len(pieces)
        first, last = joints[index], joints[following]
        if piece.straight:
            segments.append([last])
            continue
        inside = points[piece.start : piece.end + 1].copy()
        inside[0], inside[-1] = first, last
        leaving = _tangent(points, turns, piece.start, lines[index - 1], 1, options)
        arriving = _tangent(points, turns, piece.end, lines[following], -1, options)
        segments += _fit_curve(inside, leaving, arriving, options.tolerance_px)
    return joints[0], segments


def _tangent(
    points: np.ndarray,
    turns: np.ndarray,
    index: int,
    neighbour: tuple[np.ndarray, np.ndarray] | None,
    way: int,
    options: Tracing,
) -> np.ndarray:
    """Unit vector from the end of a curve into it; `way` is 1 at its start and
    -1 at its end."""
    count = len(points) - 1
    if _sharpest_turn_near(turns, index) < CORNER_ANGLE:
        if neighbour:  # carry on in the direction of the line
            return way * neighbour[1]
        vector = (
            points[(index + way * REACH) % count]
            - points[(index - way * REACH) % count]
        )
    else:
        vector = points[(index + way * REACH) % count] - points[index % count]
    length = np.linalg.norm(vector)
    return vector / length if length else np.array([float(way), 0.0])


def _bezier(curve: np.ndarray, t: np.ndarray) -> np.ndarray:
    u = 1 - t
    weights = np.stack([u**3, 3 * u**2 * t, 3 * u * t**2, t**3], axis=1)
    return weights @ curve


def _fit_curve(
    points: np.ndarray, leaving: np.ndarray, arriving: np.ndarray, tolerance: float
) -> list[list[np.ndarray]]:
    """Cubic segments through `points` with the given end directions."""
    first, last = points[0], points[-1]
    chord = np.linalg.norm(last - first)
    third = [first + leaving * chord / 3, last + arriving * chord / 3, last]
    if len(points) < 4:
        return [third]
    steps = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = steps / steps[-1]
    for _ in range(FIT_PASSES):
        u = 1 - t
        a1 = (3 * u**2 * t)[:, None] * leaving
        a2 = (3 * u * t**2)[:, None] * arriving
        base = _bezier(np.array([first, first, last, last]), t)
        rest = points - base
        matrix = np.array(
            [[(a1 * a1).sum(), (a1 * a2).sum()], [(a1 * a2).sum(), (a2 * a2).sum()]]
        )
        right = np.array([(a1 * rest).sum(), (a2 * rest).sum()])
        if abs(np.linalg.det(matrix)) > 1e-9:
            alpha, beta = np.linalg.solve(matrix, right)
        else:
            alpha = beta = chord / 3
        if alpha <= 0 or beta <= 0:
            alpha = beta = chord / 3
        curve = np.array([first, first + leaving * alpha, last + arriving * beta, last])
        error = np.linalg.norm(_bezier(curve, t) - points, axis=1)
        if error.max() <= tolerance:
            return [[curve[1], curve[2], curve[3]]]
        t = _closer(curve, points, t)
    middle = (
        int(error[ENDS:-ENDS].argmax()) + ENDS
        if len(points) > 2 * ENDS + 1
        else len(points) // 2
    )
    through = (
        points[min(middle + ENDS, len(points) - 1)] - points[max(middle - ENDS, 0)]
    )
    through = through / (np.linalg.norm(through) or 1)
    return _fit_curve(points[: middle + 1], leaving, -through, tolerance) + _fit_curve(
        points[middle:], through, arriving, tolerance
    )


def _closer(curve: np.ndarray, points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """One Newton step moving each parameter to the nearest point of the curve."""
    d1 = 3 * np.diff(curve, axis=0)
    d2 = 2 * np.diff(d1, axis=0)
    u = 1 - t
    offset = _bezier(curve, t) - points
    velocity = np.stack([u**2, 2 * u * t, t**2], axis=1) @ d1
    acceleration = np.stack([u, t], axis=1) @ d2
    top = (offset * velocity).sum(axis=1)
    bottom = (velocity * velocity).sum(axis=1) + (offset * acceleration).sum(axis=1)
    step = np.divide(top, bottom, out=np.zeros_like(top), where=np.abs(bottom) > 1e-9)
    return np.clip(t - step, 0, 1)


def to_svg(contours: list[Contour], width: int, height: int) -> str:
    def text(point: np.ndarray) -> str:
        return f"{point[0]:.2f},{point[1]:.2f}"

    commands = []
    for start, segments in contours:
        commands.append(f"M{text(start)}")
        for segment in segments:
            letter = "L" if len(segment) == 1 else "C"
            commands.append(letter + " ".join(text(p) for p in segment))
        commands.append("Z")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'\n<path d="{"".join(commands)}"/>\n</svg>\n'
    )
