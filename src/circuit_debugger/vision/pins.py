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

from dataclasses import dataclass, field

import numpy as np

from ..breadboard import TOP_ROWS
from .grid import HoleGrid

TWO_LEG = {"resistor", "led", "capacitor", "wire"}
LEG_INSET = 0.3  # legs end this many pitches inside the box edge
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
    board = np.median(image.reshape(-1, image.shape[-1]), axis=0)
    ts = np.linspace(0.1, 0.9, 25)
    xs = np.clip((a[0] + ts * (b[0] - a[0])).round().astype(int), 0, w - 1)
    ys = np.clip((a[1] + ts * (b[1] - a[1])).round().astype(int), 0, h - 1)
    samples = image[ys, xs].astype(np.float64)
    return float(np.linalg.norm(samples - board, axis=1).mean())


def two_leg_holes(
    grid: HoleGrid, box: tuple[float, float, float, float], image: np.ndarray | None = None
) -> PinEstimate | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    inset = LEG_INSET * grid.px
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    candidates: list[list[tuple[float, float]]] = []
    if w >= 2 * h:
        candidates.append([(x1 + inset, cy), (x2 - inset, cy)])
    elif h >= 2 * w:
        candidates.append([(cx, y1 + inset), (cx, y2 - inset)])
    else:
        a, b = (x1 + inset, y1 + inset), (x2 - inset, y2 - inset)
        c, d = (x1 + inset, y2 - inset), (x2 - inset, y1 + inset)
        candidates += [[a, b], [c, d], [(x1 + inset, cy), (x2 - inset, cy)]]
        candidates.append([(cx, y1 + inset), (cx, y2 - inset)])
    options = []
    for pts in candidates:
        holes, err = _snap(grid, pts)
        if holes[0] == holes[1] or err > MAX_SNAP:
            continue
        contrast = _line_contrast(image, *pts) if image is not None else 0.0
        # keep left/top leg first
        order = sorted(range(2), key=lambda i: (pts[i][0], pts[i][1]))
        est = PinEstimate({"1": holes[order[0]], "2": holes[order[1]]}, err)
        options.append((-round(contrast), err, est))
    if not options:
        return None
    return min(options, key=lambda o: (o[0], o[1]))[2]


def ic_holes(grid: HoleGrid, box: tuple[float, float, float, float]) -> PinEstimate | None:
    x1, _, x2, _ = box
    cols = []
    for col in range(1, grid.board.columns + 1):
        x, _ = grid.hole_xy(f"e{col}")
        if x1 <= x <= x2:
            cols.append(col)
    if len(cols) < 2:
        return None
    n = len(cols)
    pins = {str(i + 1): f"{TOP_ROWS[-1]}{c}" for i, c in enumerate(cols)}
    pins |= {str(n + i + 1): f"f{c}" for i, c in enumerate(reversed(cols))}
    return PinEstimate(pins, 0.0, ["IC orientation (notch) is assumed: pin 1 at the left"])


def estimate_pins(
    grid: HoleGrid,
    cls: str,
    box: tuple[float, float, float, float],
    image: np.ndarray | None = None,
) -> PinEstimate | None:
    """Pins for a detection whose box is already in warped-image pixels."""
    if cls == "ic":
        return ic_holes(grid, box)
    if cls not in TWO_LEG:
        return None
    est = two_leg_holes(grid, box, image)
    if est and cls == "led":
        est.pins = {"anode": est.pins["1"], "cathode": est.pins["2"]}
        est.notes.append("LED polarity is not visible in a box; anode assumed left/top")
    return est
