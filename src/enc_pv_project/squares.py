"""Cut the 64 per-square crops out of a photo, given the detected board grid."""

from __future__ import annotations

import cv2
import numpy as np

from enc_pv_project.board import WARP_SIZE

# Crop side / square side. >1 so pieces that overhang their square are captured.
DEFAULT_SCALE = 1.2
MAX_SCALE = 2.0  # limited by the border added around the board (half a square)


def cut_squares(
    img: np.ndarray, grid: np.ndarray, scale: float = DEFAULT_SCALE
) -> np.ndarray:
    """Return the 64 crops as an (8, 8, side, side, 3) array, indexed [row, col].

    Each crop is centered on its square and covers `scale` x the square size
    (1.2 -> 120px for a 100px square). It is a bigger window at the same pixel
    scale, not an upscale. Squares on the board's edge get the full window too:
    the area outside the board repeats the edge pixels.

    `grid` is `BoardDetection.grid`; row 0 / col 0 is the square at its corner 0.
    """
    s = WARP_SIZE // 8
    pad = s // 2  # extra border so edge squares can also get the larger window
    side = round(s * scale)
    extra = (side - s) // 2
    if scale < 1 or extra > pad:
        raise ValueError(f"scale must be between 1 and {MAX_SCALE}, got {scale}")
    end = pad + WARP_SIZE
    dst = np.array([[pad, pad], [end, pad], [end, end], [pad, end]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(grid.astype(np.float32), dst)
    big = cv2.warpPerspective(
        img, m, (WARP_SIZE + 2 * pad,) * 2, borderMode=cv2.BORDER_REPLICATE
    )
    out = np.empty((8, 8, side, side, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            y, x = pad + r * s - extra, pad + c * s - extra
            out[r, c] = big[y : y + side, x : x + side]
    return out
