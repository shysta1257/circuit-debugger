"""Draw a circuit (from JSON) as a top-down board picture.

Used by the web demo so a JSON circuit gets the same view as a photo, and handy for
checking a hand-written circuit file at a glance.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..components import IC, LED, Capacitor, Component, PowerSupply, Resistor, Wire
from ..netlist import Circuit
from .grid import HoleGrid

Box = tuple[float, float, float, float]

COLOURS = {  # BGR
    Wire: (60, 60, 200),
    Resistor: (110, 170, 215),
    LED: (40, 40, 230),
    Capacitor: (180, 120, 40),
    IC: (40, 40, 40),
}


def component_box(grid: HoleGrid, comp: Component, pad: float = 0.45) -> Box:
    pts = np.array([grid.hole_xy(h) for h in comp.pins.values()])
    p = pad * grid.px
    x1, y1 = pts.min(axis=0) - p
    x2, y2 = pts.max(axis=0) + p
    return float(x1), float(y1), float(x2), float(y2)


def draw_board(grid: HoleGrid) -> np.ndarray:
    w, h = grid.size
    img = np.full((h, w, 3), (228, 232, 235), np.uint8)
    r = max(2, round(grid.px * 0.16))
    for x, y in grid.xy:
        cv2.circle(img, (round(x), round(y)), r, (120, 120, 120), -1)
    # rail stripes
    for rail, colour in (("T+", (40, 40, 210)), ("T-", (200, 90, 30))):
        y = grid.hole_xy(f"{rail}1")[1]
        y_line = y + (-0.6 if rail == "T-" else 0.6) * grid.px
        cv2.line(img, (0, round(y_line)), (w, round(y_line)), colour, 1)
    for rail, colour in (("B+", (40, 40, 210)), ("B-", (200, 90, 30))):
        y = grid.hole_xy(f"{rail}1")[1]
        y_line = y + (-0.6 if rail == "B+" else 0.6) * grid.px
        cv2.line(img, (0, round(y_line)), (w, round(y_line)), colour, 1)
    return img


def render_circuit(circuit: Circuit, grid: HoleGrid | None = None) -> tuple[np.ndarray, dict]:
    """Returns (image, {component id: box}) for every component except power supplies."""
    grid = grid or HoleGrid(circuit.board)
    img = draw_board(grid)
    boxes: dict[str, Box] = {}
    order = sorted(circuit.components, key=lambda c: isinstance(c, Wire))  # wires on top
    for comp in order:
        if isinstance(comp, PowerSupply):
            continue
        colour = COLOURS.get(type(comp), (0, 0, 0))
        boxes[comp.id] = component_box(grid, comp)
        if isinstance(comp, IC):
            x1, y1, x2, y2 = boxes[comp.id]
            cv2.rectangle(img, (round(x1), round(y1)), (round(x2), round(y2)), colour, -1)
            continue
        a, b = (tuple(round(v) for v in grid.hole_xy(h)) for h in comp.pins.values())
        thick = max(2, round(grid.px * (0.22 if isinstance(comp, Wire) else 0.45)))
        cv2.line(img, a, b, colour, thick)
        if isinstance(comp, LED):
            cv2.circle(img, a, round(grid.px * 0.45), colour, -1)  # anode end = bulb
    return img, boxes
