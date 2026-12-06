"""Synthetic breadboard photos for testing the vision code without real photos.

A top-down board is drawn from HoleGrid, then warped into a "photo" with a known
perspective. Because the true corners and holes are known, tests can check exactly
what the pipeline recovers.
"""

from __future__ import annotations

import cv2
import numpy as np

from circuit_debugger.vision.board import transform_points
from circuit_debugger.vision.grid import HoleGrid

# Where the board's corners land in the 1000x700 photo (a mild, realistic tilt).
PHOTO_SIZE = (1000, 700)
PHOTO_CORNERS = np.array([[110, 160], [905, 120], [935, 560], [80, 590]], dtype=np.float32)


PART_COLOURS = {"wire": (40, 40, 200), "resistor": (90, 160, 210), "led": (30, 30, 230)}


def draw_top_down(grid: HoleGrid, parts=()) -> np.ndarray:
    """Board with holes; each (class, (hole_a, hole_b)) part drawn as a thick line."""
    w, h = grid.size
    img = np.full((h, w, 3), 235, np.uint8)
    for x, y in grid.xy:
        cv2.circle(img, (round(x), round(y)), max(2, round(grid.px * 0.15)), (60, 60, 60), -1)
    for cls, holes in parts:
        a, b = (tuple(round(v) for v in grid.hole_xy(hole)) for hole in (holes[0], holes[-1]))
        thickness = max(2, round(grid.px * (0.4 if cls != "wire" else 0.25)))
        cv2.line(img, a, b, PART_COLOURS.get(cls, (0, 0, 0)), thickness)
    return img


def make_photo(grid: HoleGrid, parts=()) -> tuple[np.ndarray, np.ndarray]:
    """Return (photo, H_top_down_to_photo)."""
    w, h = grid.size
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, PHOTO_CORNERS)
    background = np.full((PHOTO_SIZE[1], PHOTO_SIZE[0], 3), (40, 50, 45), np.uint8)
    warped = cv2.warpPerspective(draw_top_down(grid, parts), H, PHOTO_SIZE)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, PHOTO_SIZE)
    background[mask > 0] = warped[mask > 0]
    return background, H


def box_between(grid: HoleGrid, H: np.ndarray, *holes: str, pad: float = 0.35) -> list[float]:
    """Photo-space bounding box [x1, y1, x2, y2] around the given holes (like YOLO gives)."""
    pts = np.array([grid.hole_xy(h) for h in holes])
    p = pad * grid.px
    x1, y1 = pts.min(axis=0) - p
    x2, y2 = pts.max(axis=0) + p
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    photo = transform_points(H, corners)
    return [*photo.min(axis=0).tolist(), *photo.max(axis=0).tolist()]
