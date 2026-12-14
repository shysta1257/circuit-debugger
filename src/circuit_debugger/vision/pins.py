"""Estimate which holes a detected component's legs are in.

A detector gives a bounding box, not leg positions, so this is a heuristic:

* **Two-leg parts** (resistor, LED, capacitor, wire): the legs are at the two ends of
  the box. A long, thin box is read along its long axis. A squarish box (a part or
  wire placed diagonally) has two possible diagonals; the one whose ends both land
  closest to real holes is chosen. Both diagonals often land on holes, so when the
  image is given, the diagonal whose pixels look least like the bare board wins.
* **ICs** sit across the centre gap: pins are in row e and row f for every column the
  box covers. Pin 1 is assumed bottom-left of the top row, as in the JSON examples
  (the notch is not detected yet).
* **LED polarity** cannot be seen from a box. The anode is assumed to be the left (or
  top) leg and the result says so, so the checker can report it honestly.

Everything is done in the warped, top-down image, where holes are on a regular grid.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .grid import HoleGrid

TWO_LEG = {"resistor", "led", "capacitor", "wire"}
LEG_INSET = 0.35  # legs end this many pitches inside the box edge
MAX_SNAP = 0.75  # a leg further than this from any hole is not trusted


@dataclass
class PinEstimate:
    pins: dict[str, str]  # pin name -> hole
    snap_error: float  # mean distance (pitches) from estimated leg to chosen hole
    notes: list[str] = field(default_factory=list)


def _snap(grid: HoleGrid, pts: list[tuple[float, float]]) -> tuple[list[str], float]:
    found = [grid.nearest(x, y) for x, y in pts]
    return [n for n, _ in found], float(np.mean([d for _, d in found]))


def _line_contrast(image: np.ndarray, a: tuple[float, float], b: tuple[float, float]) -> float:
    """Mean colour distance from the board's typical colour along the segment a-b."""
    h, w = image.shape[:2]
    board = _board_colour(image)
    ts = np.linspace(0.1, 0.9, 25)
    xs = np.clip((a[0] + ts * (b[0] - a[0])).round().astype(int), 0, w - 1)
    ys = np.clip((a[1] + ts * (b[1] - a[1])).round().astype(int), 0, h - 1)
    samples = image[ys, xs].astype(np.float64)
    return float(np.linalg.norm(samples - board, axis=1).mean())


_BOARD_COLOUR: dict[tuple, np.ndarray] = {}


def _board_colour(image: np.ndarray) -> np.ndarray:
    """Typical board colour (median pixel), cached per image."""
    # id() alone could be reused by a new image; add shape and a pixel fingerprint
    key = (id(image), image.shape, int(image[::53, ::47].sum()))
    if key not in _BOARD_COLOUR:
        if len(_BOARD_COLOUR) > 8:
            _BOARD_COLOUR.clear()
        _BOARD_COLOUR[key] = np.median(image[::4, ::4].reshape(-1, image.shape[-1]), axis=0)
    return _BOARD_COLOUR[key]


def _blobs(image: np.ndarray, polygon: np.ndarray, px: float) -> list[np.ndarray]:
    """Pixel sets (N, 2 as x, y) of the non-board blobs inside ``polygon`` (the
    detection box in warped space), largest first. Hole dots are too small to count."""
    h, w = image.shape[:2]
    x0, y0 = np.maximum(np.floor(polygon.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(polygon.max(axis=0)).astype(int) + 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return []
    crop = image[y0:y1, x0:x1].astype(np.float64)
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(polygon - [x0, y0]).astype(np.int32)], 255)
    dist = np.linalg.norm(crop - _board_colour(image), axis=2)
    part = ((dist > 60) & (mask > 0)).astype(np.uint8)
    # opening removes thin printed lines (rail stripes) and specks that would join
    # separate parts into one blob; legs and wires are thicker and survive
    k = max(3, int(round(0.15 * px)) | 1)
    part = cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    out = []
    for i in order:
        if stats[i, cv2.CC_STAT_AREA] < 0.5 * px * px:
            break
        ys, xs = np.nonzero(labels == i)
        out.append(np.column_stack([xs + x0, ys + y0]).astype(np.float64))
    return out


def _part_pixels(image: np.ndarray, polygon: np.ndarray, px: float) -> np.ndarray | None:
    blobs = _blobs(image, polygon, px)
    return blobs[0] if blobs else None


def _axis_ends(pixels: np.ndarray, px: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ends of a blob along its main axis: the two leg tips.

    Plain PCA is tilted when the blob also contains a part it touches (a long wire
    crossing a resistor). With ``px`` given, the axis is found with RANSAC instead:
    the line that most pixels lie close to, and the ends are taken from the longest
    unbroken run of those pixels."""
    mean = pixels.mean(axis=0)
    _, _, vt = np.linalg.svd(pixels - mean, full_matrices=False)
    axis = vt[0]
    if px is not None and len(pixels) > 50:
        rng = np.random.default_rng(0)
        tol = 0.25 * px
        best = None
        pairs = rng.integers(0, len(pixels), (200, 2))
        for i, j in pairs:
            d = pixels[j] - pixels[i]
            n = float(np.hypot(*d))
            if n < px:
                continue
            u = d / n
            dist = np.abs((pixels - pixels[i]) @ np.array([-u[1], u[0]]))
            count = int((dist < tol).sum())
            if best is None or count > best[0]:
                best = (count, pixels[i], u)
        if best is not None:
            _, p0, u = best
            dist = np.abs((pixels - p0) @ np.array([-u[1], u[0]]))
            inl = pixels[dist < tol]
            mean = inl.mean(axis=0)
            _, _, vt = np.linalg.svd(inl - mean, full_matrices=False)
            axis = vt[0]
            proj = np.sort((inl - mean) @ axis)
            # longest run without a gap of more than 1.5 pitches (a crossing part or
            # glare can hide a short piece of a wire)
            breaks = np.nonzero(np.diff(proj) > 1.5 * px)[0]
            starts = np.r_[0, breaks + 1]
            ends = np.r_[breaks, len(proj) - 1]
            k = int(np.argmax(proj[ends] - proj[starts]))
            return mean + proj[starts[k]] * axis, mean + proj[ends[k]] * axis
    proj = (pixels - mean) @ axis
    return mean + proj.min() * axis, mean + proj.max() * axis


def _trace_ends(image: np.ndarray, a: np.ndarray, b: np.ndarray, px: float):
    """Where along the line a-b the part really is: the longest unbroken run of
    non-board pixels through the middle. Returns the two ends, or None.

    Needed because a detector's box is axis-aligned in the photo: when the photo is
    rotated or tilted the box is bigger than the part and its corners overshoot."""
    h, w = image.shape[:2]
    board = _board_colour(image)
    d = b - a
    length = float(np.hypot(*d))
    if length < 1:
        return None
    n = np.array([-d[1], d[0]]) / length
    ts = np.linspace(-0.15, 1.15, max(40, int(length / 2)))
    marked = np.zeros(len(ts), bool)
    for off in (-0.12 * px, 0.0, 0.12 * px):  # parts are a few pixels thick
        pts = a + np.outer(ts, d) + off * n
        xs = np.clip(pts[:, 0].round().astype(int), 0, w - 1)
        ys = np.clip(pts[:, 1].round().astype(int), 0, h - 1)
        dist = np.linalg.norm(image[ys, xs].astype(np.float64) - board, axis=1)
        marked |= dist > 60
    mid = int(np.argmin(np.abs(ts - 0.5)))
    if not marked[mid]:
        return None
    lo, hi = mid, mid
    while lo > 0 and marked[lo - 1]:
        lo -= 1
    while hi < len(ts) - 1 and marked[hi + 1]:
        hi += 1
    if (ts[hi] - ts[lo]) * length < 0.8 * px:  # too short to span two holes
        return None
    return a + ts[lo] * d, a + ts[hi] * d


def two_leg_options(
    grid: HoleGrid,
    box: tuple[float, float, float, float],
    image: np.ndarray | None = None,
    to_warped: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[PinEstimate]:
    """``box`` is axis-aligned in the image the detector saw. ``to_warped`` maps points
    from that image into the warped board (None = the box is already in warped space).

    Leg candidates are chosen in the detector's image (the part runs along the box's
    long axis or one of its diagonals) and only those points are warped. Warping the
    box first and taking its bounding box would make it larger than the part when
    the photo is tilted, and push the legs one hole outwards."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if image is None and w >= 2 * h:
        candidates = [[(x1, cy), (x2, cy)]]
    elif image is None and h >= 2 * w:
        candidates = [[(cx, y1), (cx, y2)]]
    else:  # with pixels to look at, let them decide between all four lines
        candidates = [
            [(x1, y1), (x2, y2)],
            [(x1, y2), (x2, y1)],
            [(x1, cy), (x2, cy)],
            [(cx, y1), (cx, y2)],
        ]
    options = []
    if image is not None:
        # Best evidence: the part's own pixels. Its main axis gives the leg tips.
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        poly = np.asarray(to_warped(corners)) if to_warped is not None else corners
        # Several parts can overlap one box (boxes of tilted photos are big). The
        # detected part runs corner-to-corner or edge-to-edge of its own box, so pick
        # the blob whose ends fit one of those lines best.
        lines = [
            np.asarray(to_warped(np.array(c, float))) if to_warped else np.array(c, float)
            for c in candidates
        ]
        # A detector's box is tight around its own part, so the right blob is the one
        # whose ends, mapped back to the detector's image, span the box best (IoU);
        # a crossing wire also passes through the box but doesn't fill it.
        back = cv2.getPerspectiveTransform(poly.astype(np.float32), corners.astype(np.float32))
        best_fit = None
        for blob in _blobs(image, poly, grid.px):
            ea, eb = _axis_ends(blob, grid.px)
            fit = min(
                min(
                    np.hypot(*(ea - ln[0])) + np.hypot(*(eb - ln[1])),
                    np.hypot(*(ea - ln[1])) + np.hypot(*(eb - ln[0])),
                )
                for ln in lines
            )
            pe = cv2.perspectiveTransform(np.array([[ea, eb]], np.float32), back)[0]
            bx1, by1 = pe.min(axis=0)
            bx2, by2 = pe.max(axis=0)
            # share of the box's width and height that this blob spans; for a thin box
            # (an axis-aligned part) only its long side counts
            fx = max(0.0, min(x2, bx2) - max(x1, bx1)) / max(w, 1.0)
            fy = max(0.0, min(y2, by2) - max(y1, by1)) / max(h, 1.0)
            cover = fx * fy if min(w, h) > max(w, h) / 4 else max(fx, fy)
            score = (-round(cover, 1), fit)
            if best_fit is None or score < best_fit[3]:
                best_fit = (fit, ea, eb, score)
        if best_fit is not None and (best_fit[0] < 3 * grid.px or -best_fit[3][0] >= 0.4):
            _, a, b, _ = best_fit
            d = b - a
            length = float(np.hypot(*d))
            if length > 0.8 * grid.px:
                step = d / length * 0.1 * grid.px
                ends = [tuple(a + step), tuple(b - step)]
                holes, err = _snap(grid, ends)
                if holes[0] != holes[1] and err <= MAX_SNAP:
                    order = sorted(range(2), key=lambda i: (ends[i][0], ends[i][1]))
                    est = PinEstimate({"1": holes[order[0]], "2": holes[order[1]]}, err)
                    options.append((-(10**9), err, est))  # always ranked first
    for raw in candidates:
        pts = np.array(raw, dtype=np.float64)
        if to_warped is not None:
            pts = np.asarray(to_warped(pts), dtype=np.float64)
        traced = _trace_ends(image, pts[0], pts[1], grid.px) if image is not None else None
        if traced is not None:
            pts = np.array(traced)
            inset_pitch = 0.1  # traced ends are the part's tips, just past the hole
        else:
            inset_pitch = LEG_INSET  # box edge: legs end a little inside it
        d = pts[1] - pts[0]
        length = float(np.hypot(*d))
        if length == 0:
            continue
        step = d / length * inset_pitch * grid.px
        ends = [tuple(pts[0] + step), tuple(pts[1] - step)]
        holes, err = _snap(grid, ends)
        if holes[0] == holes[1] or err > MAX_SNAP:
            continue
        contrast = _line_contrast(image, *ends) if image is not None else 0.0
        # keep left/top leg first
        order = sorted(range(2), key=lambda i: (ends[i][0], ends[i][1]))
        est = PinEstimate({"1": holes[order[0]], "2": holes[order[1]]}, err)
        options.append((-round(contrast), err, est))
    options.sort(key=lambda o: (o[0], o[1]))
    out, seen = [], set()
    for *_, est in options:
        key = frozenset(est.pins.values())
        if key not in seen:
            seen.add(key)
            out.append(est)
    return out


def two_leg_holes(grid, box, image=None, to_warped=None) -> PinEstimate | None:
    """Best placement of a two-leg part, or None."""
    options = two_leg_options(grid, box, image, to_warped)
    return options[0] if options else None


def ic_holes(
    grid: HoleGrid,
    box: tuple[float, float, float, float],
    pixels: np.ndarray | None = None,
) -> PinEstimate | None:
    """``box`` in warped pixels. If the chip's own ``pixels`` are known, their extent is
    used instead: a tilted photo makes the box wider than the chip."""
    x1, _, x2, _ = box
    if pixels is not None:
        x1, x2 = float(pixels[:, 0].min()), float(pixels[:, 0].max())
    cols = []
    for col in range(1, grid.board.columns + 1):
        x, _ = grid.hole_xy(f"e{col}")
        if x1 <= x <= x2:
            cols.append(col)
    if len(cols) < 2:
        return None
    n = len(cols)
    # Pin 1 is bottom-left (notch to the left): pins 1..n run left to right along the
    # gap row that is lower in the picture, n+1..2n back along the upper one.
    lower, upper = sorted("ef", key=lambda r: -grid.hole_xy(f"{r}1")[1])
    pins = {str(i + 1): f"{lower}{c}" for i, c in enumerate(cols)}
    pins |= {str(n + i + 1): f"{upper}{c}" for i, c in enumerate(reversed(cols))}
    return PinEstimate(pins, 0.0, ["IC orientation (notch) is assumed: pin 1 at the left"])


def estimate_pin_options(
    grid: HoleGrid,
    cls: str,
    box: tuple[float, float, float, float],
    image: np.ndarray | None = None,
    to_warped: Callable[[np.ndarray], np.ndarray] | None = None,
) -> PinEstimate | None:
    """Possible pin placements for one detection, best first. ``box`` is in the
    detector's image; ``to_warped`` maps its points into the warped board (None if
    the box is already in warped pixels)."""
    if cls == "ic":
        x1, y1, x2, y2 = box
        poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
        if to_warped is not None:
            poly = np.asarray(to_warped(poly))
        pixels = _part_pixels(image, poly, grid.px) if image is not None else None
        est = ic_holes(grid, (*poly.min(axis=0), *poly.max(axis=0)), pixels)
        return [est] if est else []
    if cls not in TWO_LEG:
        return []
    options = two_leg_options(grid, box, image, to_warped)
    if cls == "led":
        for est in options:
            est.pins = {"anode": est.pins["1"], "cathode": est.pins["2"]}
            est.notes.append("LED polarity is not visible in a box; anode assumed left/top")
    return options


def estimate_pins(grid, cls, box, image=None, to_warped=None) -> PinEstimate | None:
    """Best pin placement for one detection, or None."""
    options = estimate_pin_options(grid, cls, box, image, to_warped)
    return options[0] if options else None
