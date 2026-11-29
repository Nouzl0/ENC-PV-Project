"""Work out how a detected board is rotated, at inference time.

`detect_board` returns the grid starting at an arbitrary corner, so predictions come out
in image order. `auto_rotations` finds the number of 90 deg clockwise turns that brings
them to the standard view (a8 top-left, white at the bottom), in two steps:

1. Colour parity. In the standard view a square (row, col) is light when row + col is
   even, so which parity looks lighter in the photo leaves two candidates, {0, 2} or
   {1, 3}.
2. Pieces. Of the two candidates take the one that puts white pieces on lower ranks
   than black ones.

Boards with few pieces can fool step 2; pass an explicit rotation then.
"""

from __future__ import annotations

import numpy as np

from enc_pv_project.classes import BLACK_CLASSES, WHITE_CLASSES
from enc_pv_project.squares import SQUARE

PATCH = 8  # px of each square corner sampled to judge the square's colour


def _mean_rank(grid: np.ndarray, classes: range) -> float | None:
    """Mean rank (1..8) of the pieces of one colour in a standard-view (8, 8) grid."""
    rows = np.nonzero(np.isin(grid, list(classes)))[0]
    return float(np.mean(8 - rows)) if len(rows) else None


def auto_rotations(tiles: np.ndarray, labels: np.ndarray) -> int:
    """Rotation (0..3) for predictions `labels` (8, 8), image order.

    `tiles` are the (8, 8, side, side, 3) crops of the same board, as cut by
    `squares.slice_squares`; their square corners tell light from dark squares.
    """
    extra = (tiles.shape[2] - SQUARE) // 2  # window beyond the square, each side
    lo, hi = extra, extra + SQUARE
    gray = tiles.mean(axis=-1)
    corners = (
        gray[:, :, lo : lo + PATCH, lo : lo + PATCH],
        gray[:, :, lo : lo + PATCH, hi - PATCH : hi],
        gray[:, :, hi - PATCH : hi, lo : lo + PATCH],
        gray[:, :, hi - PATCH : hi, hi - PATCH : hi],
    )
    brightness = np.mean([c.mean(axis=(2, 3)) for c in corners], axis=0)  # (8, 8)
    even = (np.indices((8, 8)).sum(axis=0) % 2) == 0
    candidates = (
        (0, 2) if brightness[even].mean() > brightness[~even].mean() else (1, 3)
    )

    def score(k: int) -> float:
        standard = np.rot90(labels, k)
        black, white = (
            _mean_rank(standard, BLACK_CLASSES),
            _mean_rank(standard, WHITE_CLASSES),
        )
        return 0.0 if black is None or white is None else black - white

    return max(candidates, key=score)
