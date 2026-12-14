"""Where every hole is in the warped (top-down) board image.

Breadboard holes are on a 2.54 mm (0.1 inch) grid, so after warping, hole positions
are fixed. Positions are described in **pitch units** (1 = distance between two
neighbouring holes) and scaled by ``px_per_pitch``.

Default layout: the 830-point board used for this project's dataset, photographed
with column 1 on the left (measured from a photo of the empty board):

    T+  T-          top rails (50 holes, in groups of 5)
    j i h g f       terminal rows
    (centre gap)
    e d c b a
    B+  B-          bottom rails

Other boards differ (row order, rail order, spacing). The numbers live in
``BoardGeometry``; ``GEOMETRIES`` holds named layouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..breadboard import ROWS, Breadboard


@dataclass(frozen=True)
class BoardGeometry:
    """Layout in pitch units (1 = 2.54 mm). Defaults: this project's 830-point board."""

    margin_x: float = 1.7  # board edge -> column 1
    margin_y: float = 1.3  # board edge -> first rail row
    rail_rows: tuple[str, str, str, str] = ("T+", "T-", "B+", "B-")  # top to bottom
    row_order: str = "jihgfedcba"  # terminal rows, top to bottom
    rail_to_terminal: float = 2.87  # rail row -> nearest terminal row
    centre_gap: float = 2.9  # between the two halves (row to row)
    rail_x_offset: float = 2.0  # column 1 -> rail hole 1
    rail_group: int = 5  # rails have a gap after every 5 holes


GEOMETRIES = {
    "830-j-top": BoardGeometry(),
    # a common alternative: row a at the top, - rail at the very top
    "a-top": BoardGeometry(
        margin_x=1.5,
        margin_y=1.0,
        rail_rows=("T-", "T+", "B+", "B-"),
        row_order="abcdefghij",
        rail_to_terminal=2.0,
        centre_gap=3.0,
    ),
}


class HoleGrid:
    """Pixel position of every hole in the warped image, and the reverse lookup."""

    def __init__(
        self,
        board: Breadboard | None = None,
        geometry: BoardGeometry | None = None,
        px_per_pitch: float = 20.0,
    ):
        self.board = board or Breadboard()
        self.geom = g = geometry or BoardGeometry()
        self.px = px_per_pitch

        if sorted(g.row_order) != sorted(ROWS):
            raise ValueError(f"row_order must contain each of {ROWS} once")
        top_rail_y = [g.margin_y, g.margin_y + 1]
        row_y = {}
        y = top_rail_y[1] + g.rail_to_terminal
        for i, r in enumerate(g.row_order):
            if i == 5:
                y += g.centre_gap - 1
            row_y[r] = y
            y += 1
        bottom_rail_y = [y - 1 + g.rail_to_terminal, y + g.rail_to_terminal]
        self.height_pitch = bottom_rail_y[1] + g.margin_y

        names, xy = [], []
        for col in range(1, self.board.columns + 1):
            for r in ROWS:
                names.append(f"{r}{col}")
                xy.append((g.margin_x + col - 1, row_y[r]))
        rail_y = dict(zip(g.rail_rows, top_rail_y + bottom_rail_y, strict=True))
        rail_end = 0.0
        for rail, ry in rail_y.items():
            for n in range(1, self.board.rail_length + 1):
                x = g.margin_x + g.rail_x_offset + (n - 1) + (n - 1) // g.rail_group
                rail_end = max(rail_end, x)
                names.append(f"{rail}{n}")
                xy.append((x, ry))
        self.width_pitch = max(g.margin_x * 2 + self.board.columns - 1, rail_end + g.margin_x)

        self.names = names
        self.xy = np.array(xy, dtype=np.float64) * self.px
        self._index = {n: i for i, n in enumerate(names)}

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels of the warped image this grid describes."""
        return round(self.width_pitch * self.px), round(self.height_pitch * self.px)

    def hole_xy(self, name: str) -> tuple[float, float]:
        x, y = self.xy[self._index[self.board.hole(name).name]]
        return float(x), float(y)

    def nearest(self, x: float, y: float) -> tuple[str, float]:
        """Closest hole and its distance in pitch units."""
        d = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
        i = int(np.argmin(d))
        return self.names[i], float(d[i]) / self.px

    def hole_at(self, x: float, y: float, max_dist: float = 0.6) -> str | None:
        """Hole under a pixel, or None if no hole is within ``max_dist`` pitches."""
        name, dist = self.nearest(x, y)
        return name if dist <= max_dist else None
