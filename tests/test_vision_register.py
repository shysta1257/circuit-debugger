"""Grid registration on a REAL photo (tests/data/empty_board.png: the project's
830-point board, white on a white table) and on synthetic photos."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from circuit_debugger.vision.board import find_board_corners, transform_points, warp_board
from circuit_debugger.vision.grid import HoleGrid
from circuit_debugger.vision.register import detect_hole_points, register_to_holes

from .synth import make_photo

REAL = Path(__file__).parent / "data" / "empty_board.png"


@pytest.fixture(scope="module")
def real_photo():
    img = cv2.imread(str(REAL))
    assert img is not None
    return img


def test_holes_are_detected_in_real_photo(real_photo):
    # 630 terminal + 200 rail holes; a few printed characters may also pass
    assert 800 <= len(detect_hole_points(real_photo)) <= 900


def test_outline_alone_fails_on_white_background(real_photo):
    # the documented failure that registration exists for
    corners = find_board_corners(real_photo)
    h, w = real_photo.shape[:2]
    assert np.abs(corners - [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).max() < 3


def test_registration_on_real_photo(real_photo):
    grid = HoleGrid()
    _, H0 = warp_board(real_photo, find_board_corners(real_photo), grid.size)
    H, info = register_to_holes(real_photo, H0, grid)
    assert info["used"] and info["matched"] >= 800
    assert info["residual"] < 0.15  # pitches
    # every grid hole lands on a dark hole in the warped photo
    warped = cv2.cvtColor(cv2.warpPerspective(real_photo, H, grid.size), cv2.COLOR_BGR2GRAY)
    board = np.median(warped)
    for name in ("j1", "a1", "j63", "a63", "T+1", "T-50", "B+1", "B-50", "e30", "f30"):
        x, y = (round(v) for v in grid.hole_xy(name))
        # darkest pixel within 0.15 pitch (3 px) of the predicted centre is a hole
        assert warped[y - 3 : y + 4, x - 3 : x + 4].min() < board - 60, name


def test_registration_recovers_from_a_bad_start():
    grid = HoleGrid()
    photo, H_true = make_photo(grid)
    rough = find_board_corners(photo) + np.array([[15, -10], [-12, 8], [10, 12], [-8, -9]])
    _, H0 = warp_board(photo, rough, grid.size)
    H, info = register_to_holes(photo, H0, grid)
    assert info["used"]
    pts = grid.xy[::37]
    back = transform_points(H, transform_points(H_true, pts))
    assert np.abs(back - pts).max() < 0.2 * grid.px


def test_no_holes_means_no_change():
    blank = np.full((300, 600, 3), 230, np.uint8)
    H0 = np.eye(3)
    H, info = register_to_holes(blank, H0, HoleGrid())
    assert H is H0 and not info["used"]
