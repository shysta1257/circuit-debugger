"""Fit the hole grid to the holes visible in the photo.

Finding the board by its outline fails when a white board lies on a light table.
The holes are a much better feature: hundreds of small dark squares in a known
pattern. Given a rough photo -> board transform (from the outline, from detected
``board_corner`` boxes, or just the whole image), this:

1. detects hole-like dots in the photo,
2. maps them with the rough transform and measures their spacing (the pitch),
3. finds the shift that puts the most dots on predicted holes. A breadboard is nearly
   periodic, but the rail gaps (after every 5 holes), the centre gap and the board ends
   make the true shift score clearly highest,
4. fits a homography from all matched dots, and repeats the matching once.

Holes hidden under parts simply don't vote; a few hundred visible holes are plenty.
"""

from __future__ import annotations

import cv2
import numpy as np

from .board import transform_points
from .grid import HoleGrid


def detect_hole_points(image: np.ndarray) -> np.ndarray:
    """Centres (N, 2) of small, dark, roughly square blobs (breadboard holes)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    block = max(15, (min(gray.shape) // 25) | 1)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15
    )
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return np.zeros((0, 2))
    area = stats[1:, cv2.CC_STAT_AREA].astype(float)
    w = stats[1:, cv2.CC_STAT_WIDTH].astype(float)
    h = stats[1:, cv2.CC_STAT_HEIGHT].astype(float)
    fill = area / np.maximum(w * h, 1)
    shaped = (area >= 4) & (w < 3 * h) & (h < 3 * w) & (fill > 0.4)
    if not shaped.any():
        return np.zeros((0, 2))
    typical = np.median(area[shaped])  # most small square blobs are holes
    keep = shaped & (area > 0.35 * typical) & (area < 2.5 * typical)
    return centres[1:][keep]


def _pitch(points: np.ndarray) -> tuple[float, float]:
    """Median horizontal and vertical spacing between neighbouring points. Each
    direction is measured on its own: after a rough warp the two can differ a lot,
    so the overall nearest neighbour would always be in the same direction."""
    dx, dy = [], []
    for p in points:
        d = points - p
        horiz = (np.abs(d[:, 1]) < 0.3 * np.abs(d[:, 0])) & (d[:, 0] > 0)
        vert = (np.abs(d[:, 0]) < 0.3 * np.abs(d[:, 1])) & (d[:, 1] > 0)
        if horiz.any():
            dx.append(d[horiz, 0].min())
        if vert.any():
            dy.append(d[vert, 1].min())
    if len(dx) < 10 or len(dy) < 10:
        raise ValueError("too few holes visible to measure the pitch")
    return float(np.median(dx)), float(np.median(dy))


def _match(grid: HoleGrid, pts: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (point, grid hole) whose distance is below ``tol`` pitches."""
    d = np.hypot(pts[:, None, 0] - grid.xy[None, :, 0], pts[:, None, 1] - grid.xy[None, :, 1])
    j = np.argmin(d, axis=1)
    ok = d[np.arange(len(pts)), j] < tol * grid.px
    return np.nonzero(ok)[0], j[ok]


def register_to_holes(
    image: np.ndarray, H0: np.ndarray, grid: HoleGrid, min_matches: int = 40
) -> tuple[np.ndarray, dict]:
    """Refine a photo -> warped-board homography using the visible holes.

    Returns (H, info). If too few holes match, H0 is returned unchanged and
    ``info["used"]`` is False, so the caller can keep the rough result.
    """
    photo_pts = detect_hole_points(image)
    info = {"holes_detected": len(photo_pts), "matched": 0, "used": False}
    if len(photo_pts) < min_matches:
        return H0, info
    pts = transform_points(H0, photo_pts)
    # keep points that land on or near the board
    w, h = grid.size
    inside = (pts[:, 0] > -0.2 * w) & (pts[:, 0] < 1.2 * w) & (pts[:, 1] > -0.2 * h)
    inside &= pts[:, 1] < 1.2 * h
    photo_pts, pts = photo_pts[inside], pts[inside]
    if len(pts) < min_matches:
        return H0, info
    try:
        px, py = _pitch(pts)
    except ValueError:
        return H0, info
    sx, sy = grid.px / px, grid.px / py
    scaled = pts * [sx, sy]

    # Start in the middle: a small error in the measured pitch adds up over 63
    # columns, but near the centre it is still far below one hole.
    centre = np.median(scaled, axis=0)
    near = np.abs(scaled - centre) < [8 * grid.px, 9 * grid.px]
    core = scaled[near.all(axis=1)]
    if len(core) < 20:
        return H0, info

    # 1) Sub-hole phase: vote with every (dot, hole) pair, bins of 1/4 pitch. A
    #    breadboard is almost periodic, so this fixes the alignment *within* one
    #    pitch reliably, but not which whole-hole shift is right.
    offsets = (grid.xy[None, :, :] - core[:, None, :]).reshape(-1, 2)
    b = grid.px / 4
    keys, counts = np.unique(np.round(offsets / b).astype(np.int64), axis=0, return_counts=True)
    phase = keys[np.argmax(counts)] * b

    # 2) Whole-hole shift: try every shift and count dots that land on a hole, using
    #    a lookup image of "near a hole" cells. Board ends, rail gaps and the centre
    #    gap make the true shift the clear winner.
    cell = grid.px / 5
    w_cells, h_cells = (int(v / cell) + 1 for v in grid.size)
    occ = np.zeros((h_cells, w_cells), bool)
    r = int(np.ceil(0.3 * grid.px / cell))
    hx, hy = (grid.xy / cell).astype(int).T
    for ddy in range(-r, r + 1):
        for ddx in range(-r, r + 1):
            occ[np.clip(hy + ddy, 0, h_cells - 1), np.clip(hx + ddx, 0, w_cells - 1)] = True
    base = scaled + phase
    n_cols = int(grid.size[0] / grid.px) + 2
    n_rows = int(grid.size[1] / grid.px) + 2
    best, best_n = None, -1
    for sy_ in range(-n_rows, n_rows + 1):
        for sx_ in range(-n_cols, n_cols + 1):
            q = ((base + [sx_ * grid.px, sy_ * grid.px]) / cell).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < w_cells) & (q[:, 1] >= 0) & (q[:, 1] < h_cells)
            n = int(occ[q[ok, 1], q[ok, 0]].sum())
            if n > best_n:
                best, best_n = phase + [sx_ * grid.px, sy_ * grid.px], n
    if best_n < 20:
        return H0, info

    # Grow: fit on points near the anchor, then widen the region and refit.
    current = scaled + best
    anchor = centre + best
    H = H0
    for radius in (8, 14, 24, 40, 1e9):
        region = (np.abs(current - anchor) < radius * grid.px).all(axis=1)
        i, j = _match(grid, current[region], 0.4)
        i = np.nonzero(region)[0][i]
        if len(i) < 12:
            continue
        H_new, _ = cv2.findHomography(
            photo_pts[i].astype(np.float32),
            grid.xy[j].astype(np.float32),
            cv2.RANSAC,
            0.25 * grid.px,
        )
        if H_new is None:
            continue
        H = H_new
        current = transform_points(H, photo_pts)
    i, j = _match(grid, current, 0.25)
    if len(i) < min_matches:
        return H0, info
    residual = np.hypot(*(current[i] - grid.xy[j]).T) / grid.px
    info.update(matched=int(len(i)), residual=float(np.median(residual)), used=True)
    return H, info
