"""Find the breadboard in a photo and warp it to a straight, top-down view.

A breadboard is a large, light, rectangular object. Classic approach (no learning):
grayscale -> blur -> Otsu threshold -> largest contour -> simplify it to 4 corners.
If the YOLO model also detects the 4 ``board_corner`` boxes, those are used instead,
which is more robust on light backgrounds.

The 4 corners give a **homography** (a 3x3 perspective transform) that maps the photo
onto a fixed-size rectangle, so after warping every hole sits at a known pixel.
"""

from __future__ import annotations

import cv2
import numpy as np


class BoardNotFoundError(ValueError):
    """No board-shaped region was found in the image."""


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    The long side of the board is made horizontal, so a photo taken in portrait
    still gives a landscape board. (A board photographed upside down cannot be told
    apart from one the right way up; that is a known limitation.)
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]  # clockwise in image coordinates, starting top-left-ish
    # start at the point with the smallest x + y (top-left)
    start = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)
    top = np.linalg.norm(pts[1] - pts[0])
    side = np.linalg.norm(pts[3] - pts[0])
    if side > top:  # portrait: rotate so the long edge is the top edge
        pts = np.roll(pts, -1, axis=0)
    return pts


def find_board_corners(image: np.ndarray, min_area_fraction: float = 0.15) -> np.ndarray:
    """Corners of the largest light quadrilateral in the image, ordered (see above)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # close the holes and the centre gap so the board is one solid blob
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise BoardNotFoundError("no light region found")
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < min_area_fraction * gray.shape[0] * gray.shape[1]:
        raise BoardNotFoundError("largest light region is too small to be the board")
    hull = cv2.convexHull(biggest)
    peri = cv2.arcLength(hull, True)
    rough = None
    for eps in (0.01, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            rough = order_corners(approx)
            break
    if rough is None:  # fall back to the tightest rotated rectangle
        rough = order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))
    return refine_corners(biggest.reshape(-1, 2).astype(np.float32), rough)


def refine_corners(contour: np.ndarray, rough: np.ndarray) -> np.ndarray:
    """Fit a straight line to the contour points along each side and intersect
    neighbouring lines. A polygon approximation only picks existing contour points,
    which can sit a few percent away from the true corner."""
    lines = []
    for i in range(4):
        a, b = rough[i], rough[(i + 1) % 4]
        d = b - a
        length = float(np.hypot(*d))
        if length == 0:
            return rough
        n = np.array([-d[1], d[0]]) / length
        t = ((contour - a) @ d) / length**2
        dist = np.abs((contour - a) @ n)
        # middle 80% of the side, close to it: avoids the rounded corners themselves
        near = contour[(t > 0.1) & (t < 0.9) & (dist < max(4.0, 0.03 * length))]
        if len(near) < 10:
            return rough
        vx, vy, x0, y0 = cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        m = np.array([d1, -d2]).T
        if abs(np.linalg.det(m)) < 1e-6:
            return rough
        t, _ = np.linalg.solve(m, p2 - p1)
        out.append(p1 + t * d1)
    refined = np.array(out, dtype=np.float32)
    # trust the refinement only if it stays close to the rough corners
    if np.abs(refined - rough).max() > 0.1 * float(np.ptp(rough[:, 0])):
        return rough
    return refined


def corners_from_points(points: list[tuple[float, float]]) -> np.ndarray:
    """Order 4 corner points, e.g. centres of detected ``board_corner`` boxes."""
    if len(points) != 4:
        raise BoardNotFoundError(f"need exactly 4 board corners, got {len(points)}")
    return order_corners(np.array(points, dtype=np.float32))


def warp_board(
    image: np.ndarray, corners: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Warp the board to ``size`` = (width, height). Returns (warped image, homography)."""
    w, h = size
    target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), target)
    return cv2.warpPerspective(image, H, (w, h)), H


def transform_points(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a homography to an (N, 2) array of points."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)
