"""Cut the 64 per-square crops out of a photo, given the detected board grid.

Two steps, so the slow, scale-independent one can be cached:
    warp_padded   photo + grid -> top-down board image (with a border)
    slice_squares board image  -> 64 crops at a chosen scale
`cut_squares` does both.
"""

from __future__ import annotations

import cv2
import numpy as np

from enc_pv_project.board import WARP_SIZE

# Crop side / square side. >1 so pieces that overhang their square are captured.
DEFAULT_SCALE = 1.2
MAX_SCALE = 2.0  # limited by the border added around the board (half a square)

SQUARE = WARP_SIZE // 8  # px of one square in the warped board
PAD = SQUARE // 2  # extra border so edge squares can also get the larger window


def warp_padded(img: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Top-down view of the board, `PAD` px of border on every side.

    `grid` is `BoardDetection.grid`; row 0 / col 0 of the result is the square at its
    corner 0. The area outside the board repeats the edge pixels.
    """
    end = PAD + WARP_SIZE
    dst = np.array([[PAD, PAD], [end, PAD], [end, end], [PAD, end]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(grid.astype(np.float32), dst)
    return cv2.warpPerspective(
        img, m, (WARP_SIZE + 2 * PAD,) * 2, borderMode=cv2.BORDER_REPLICATE
    )


def slice_squares(big: np.ndarray, scale: float = DEFAULT_SCALE) -> np.ndarray:
    """The 64 crops of a `warp_padded` image, shape (8, 8, side, side, 3), [row, col].

    Each crop is centered on its square and covers `scale` x the square size
    (1.2 -> 120px for a 100px square). It is a bigger window at the same pixel
    scale, not an upscale.
    """
    side = round(SQUARE * scale)
    extra = (side - SQUARE) // 2
    if scale < 1 or extra > PAD:
        raise ValueError(f"scale must be between 1 and {MAX_SCALE}, got {scale}")
    out = np.empty((8, 8, side, side, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            y, x = PAD + r * SQUARE - extra, PAD + c * SQUARE - extra
            out[r, c] = big[y : y + side, x : x + side]
    return out


def cut_squares(
    img: np.ndarray, grid: np.ndarray, scale: float = DEFAULT_SCALE
) -> np.ndarray:
    """Photo + grid -> the 64 crops as an (8, 8, side, side, 3) array, [row, col]."""
    return slice_squares(warp_padded(img, grid), scale)
