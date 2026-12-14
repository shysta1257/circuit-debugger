import numpy as np
import pytest

from circuit_debugger.breadboard import Breadboard
from circuit_debugger.vision.board import (
    BoardNotFoundError,
    corners_from_points,
    find_board_corners,
    order_corners,
    transform_points,
    warp_board,
)
from circuit_debugger.vision.grid import HoleGrid

from .synth import PHOTO_CORNERS, make_photo


def test_order_corners_any_input_order():
    shuffled = PHOTO_CORNERS[[2, 0, 3, 1]]
    assert np.allclose(order_corners(shuffled), PHOTO_CORNERS)


def test_order_corners_portrait_becomes_landscape():
    tall = np.array([[0, 0], [100, 0], [100, 300], [0, 300]], dtype=np.float32)
    ordered = order_corners(tall)
    assert np.linalg.norm(ordered[1] - ordered[0]) == pytest.approx(300)


def test_find_board_in_synthetic_photo():
    photo, _ = make_photo(HoleGrid())
    found = find_board_corners(photo)
    assert np.abs(found - PHOTO_CORNERS).max() < 2  # pixels


def test_no_board_in_empty_image():
    with pytest.raises(BoardNotFoundError):
        find_board_corners(np.zeros((200, 300, 3), np.uint8))


def test_corners_from_points_needs_four():
    with pytest.raises(BoardNotFoundError):
        corners_from_points([(0, 0), (1, 1)])


def test_warp_puts_holes_where_the_grid_says():
    grid = HoleGrid()
    photo, H_true = make_photo(grid)
    warped, H = warp_board(photo, find_board_corners(photo), grid.size)
    assert warped.shape[:2] == (grid.size[1], grid.size[0])
    # a hole drawn in the photo maps back to (almost) its grid position
    for name in ("a1", "j63", "e30", "f30", "T+1", "B-50"):
        in_photo = transform_points(H_true, np.array([grid.hole_xy(name)]))
        back = transform_points(H, in_photo)[0]
        assert grid.hole_at(*back) == name


def test_grid_layout():
    grid = HoleGrid(px_per_pitch=10)
    ax, ay = grid.hole_xy("a1")
    assert grid.hole_xy("a2") == pytest.approx((ax + 10, ay))
    assert grid.hole_xy("b1") == pytest.approx((ax, ay - 10))  # row a is at the bottom
    assert grid.hole_xy("j1")[1] < grid.hole_xy("a1")[1]
    assert grid.hole_xy("e1")[1] - grid.hole_xy("f1")[1] == pytest.approx(29)  # centre gap
    assert grid.hole_xy("T+1")[1] < grid.hole_xy("T-1")[1]  # + above - on this board
    # rails: gap after every 5 holes
    assert grid.hole_xy("T+6")[0] - grid.hole_xy("T+5")[0] == pytest.approx(20)
    assert len(grid.names) == 63 * 10 + 4 * 50


def test_grid_reverse_lookup():
    grid = HoleGrid()
    for name in ("c14", "T-7", "B+50", "j1"):
        x, y = grid.hole_xy(name)
        assert grid.hole_at(x + 4, y - 3) == name
    x, ye = grid.hole_xy("e10")
    _, yf = grid.hole_xy("f10")
    assert grid.hole_at(x, (ye + yf) / 2) is None  # in the centre gap


def test_other_board_layouts():
    from circuit_debugger.vision.grid import GEOMETRIES, BoardGeometry

    grid = HoleGrid(geometry=GEOMETRIES["a-top"])
    assert grid.hole_xy("a1")[1] < grid.hole_xy("j1")[1]
    assert grid.hole_xy("T-1")[1] < grid.hole_xy("T+1")[1]
    with pytest.raises(ValueError, match="row_order"):
        HoleGrid(geometry=BoardGeometry(row_order="abc"))


def test_grid_follows_board_size():
    grid = HoleGrid(Breadboard(columns=30, rail_length=25))
    assert len(grid.names) == 30 * 10 + 4 * 25
