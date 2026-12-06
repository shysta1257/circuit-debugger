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


def draw_top_down(grid: HoleGrid) -> np.ndarray:
    w, h = grid.size
    img = np.full((h, w, 3), 235, np.uint8)
    for x, y in grid.xy:
        cv2.circle(img, (round(x), round(y)), max(2, round(grid.px * 0.15)), (60, 60, 60), -1)
    return img


def make_photo(grid: HoleGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return (photo, H_top_down_to_photo)."""
    w, h = grid.size
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, PHOTO_CORNERS)
    background = np.full((PHOTO_SIZE[1], PHOTO_SIZE[0], 3), (40, 50, 45), np.uint8)
    warped = cv2.warpPerspective(draw_top_down(grid), H, PHOTO_SIZE)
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
