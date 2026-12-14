"""Photo + detections -> Circuit, plus a debug image.

    photo -> board corners -> warp -> detection boxes into warped space
          -> pin estimation -> Circuit (same model as the JSON format)

The power supply is not visible in a photo, so where it connects is an input
(default: + on the top + rail, - on the top - rail).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..breadboard import Breadboard
from ..components import IC, LED, Capacitor, Component, PowerSupply, Resistor, Wire
from ..netlist import Circuit
from ..rules import Issue, Severity
from .board import corners_from_points, find_board_corners, transform_points, warp_board
from .detect import Detection
from .grid import BoardGeometry, HoleGrid
from .pins import estimate_pin_options
from .register import register_to_holes

ID_PREFIX = {"resistor": "R", "led": "D", "capacitor": "C", "wire": "W", "ic": "U"}
CORNER_CLASS = "board_corner"


@dataclass
class PhotoResult:
    circuit: Circuit
    warped: np.ndarray
    homography: np.ndarray  # photo -> warped
    grid: HoleGrid
    boxes: dict[str, tuple[float, float, float, float]]  # component id -> warped box
    skipped: list[tuple[Detection, str]] = field(default_factory=list)  # (detection, why)
    notes: list[str] = field(default_factory=list)
    guessed_polarity: set[str] = field(default_factory=set)  # LED ids
    registration: dict = field(default_factory=dict)  # hole-fit details


def _warped_box(H: np.ndarray, box: tuple[float, float, float, float]) -> tuple:
    x1, y1, x2, y2 = box
    pts = transform_points(H, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
    return (*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist())


def _make(cls: str, cid: str, pins: dict[str, str]) -> Component:
    if cls == "resistor":
        return Resistor(cid, pins)
    if cls == "led":
        return LED(cid, pins)
    if cls == "capacitor":
        return Capacitor(cid, pins)
    if cls == "wire":
        return Wire(cid, pins)
    return IC(cid, pins, pin_count=len(pins))


def circuit_from_photo(
    image: np.ndarray,
    detections: list[Detection],
    board: Breadboard | None = None,
    geometry: BoardGeometry | None = None,
    supply: tuple[str, str] = ("T+1", "T-1"),
    volts: float = 5.0,
    min_conf: float = 0.25,
) -> PhotoResult:
    board = board or Breadboard()
    grid = HoleGrid(board, geometry)
    corners_pts = [d.centre for d in detections if d.cls == CORNER_CLASS]
    corners = (
        corners_from_points(corners_pts) if len(corners_pts) == 4 else find_board_corners(image)
    )
    _, H = warp_board(image, corners, grid.size)
    # The outline only gives a rough fit (and none on a light background); the
    # visible holes pin the grid down exactly.
    H, reg = register_to_holes(image, H, grid)
    warped = cv2.warpPerspective(image, H, grid.size)

    circuit = Circuit(board=board)
    circuit.add(PowerSupply("V1", {"+": supply[0], "-": supply[1]}, volts=volts))
    result = PhotoResult(circuit, warped, H, grid, {}, registration=reg)
    if not reg["used"]:
        result.notes.append("could not fit the grid to the holes; using the board outline")
    used: dict[str, str] = {board.hole(h).name: "V1" for h in supply}  # hole -> component id
    counters: dict[str, int] = {}

    parts = [d for d in detections if d.cls != CORNER_CLASS]
    for det in sorted(parts, key=lambda d: (-d.conf, d.box)):
        if det.conf < min_conf:
            result.skipped.append((det, f"confidence {det.conf:.2f} below {min_conf}"))
            continue
        if det.cls not in ID_PREFIX:
            result.skipped.append((det, f"unknown class {det.cls!r}"))
            continue
        box = _warped_box(H, det.box)
        options = estimate_pin_options(
            grid, det.cls, det.box, warped, lambda pts: transform_points(H, pts)
        )
        if not options:
            result.skipped.append((det, "legs could not be placed on holes"))
            continue
        # best placement whose holes are still free (an earlier part may already
        # sit in this part's first-choice hole)
        est = next((o for o in options if not set(o.pins.values()) & set(used)), None)
        if est is None:
            taken = [h for h in options[0].pins.values() if h in used]
            result.skipped.append(
                (det, f"hole(s) {', '.join(taken)} already used by {used[taken[0]]}")
            )
            continue
        counters[det.cls] = counters.get(det.cls, 0) + 1
        cid = f"{ID_PREFIX[det.cls]}{counters[det.cls]}"
        circuit.add(_make(det.cls, cid, est.pins))
        result.boxes[cid] = box
        for h in est.pins.values():
            used[h] = cid
        if det.cls == "led":
            result.guessed_polarity.add(cid)
        for note in est.notes:
            if note not in result.notes:
                result.notes.append(note)
    return result


def soften_polarity(issues: list[Issue], guessed: set[str]) -> list[Issue]:
    """A photo cannot show LED polarity, so 'led-reversed' on a guessed LED is only a hint."""
    out = []
    for i in issues:
        if i.rule == "led-reversed" and set(i.components) & guessed:
            i = Issue(
                "led-polarity-unknown",
                Severity.WARNING,
                f"check the direction of {', '.join(i.components)}",
                "The photo does not show which LED leg is longer. Make sure the anode (long "
                "leg) is on the + side and the cathode (flat edge) is on the - side.",
                i.components,
                i.holes,
            )
        out.append(i)
    return out


def annotate(result: PhotoResult, issues: list[Issue]) -> np.ndarray:
    """Warped board with the hole grid, component boxes and problem holes drawn on it."""
    return annotate_board(result.warped, result.grid, result.circuit, result.boxes, issues)


def annotate_board(
    image: np.ndarray,
    grid: HoleGrid,
    circuit: Circuit,
    boxes: dict[str, tuple[float, float, float, float]],
    issues: list[Issue],
) -> np.ndarray:
    img = image.copy()
    for x, y in grid.xy:
        cv2.circle(img, (round(x), round(y)), 2, (200, 200, 200), -1)
    bad = {h for i in issues for h in i.holes}
    flagged = {c for i in issues for c in i.components}
    for cid, (x1, y1, x2, y2) in boxes.items():
        colour = (0, 0, 255) if cid in flagged else (0, 170, 0)
        cv2.rectangle(img, (round(x1), round(y1)), (round(x2), round(y2)), colour, 2)
        cv2.putText(img, cid, (round(x1), round(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        for h in circuit.component(cid).pins.values():
            hx, hy = grid.hole_xy(h)
            r = round(grid.px * 0.4)
            cv2.circle(img, (round(hx), round(hy)), r, (0, 0, 255) if h in bad else colour, 2)
    return img
