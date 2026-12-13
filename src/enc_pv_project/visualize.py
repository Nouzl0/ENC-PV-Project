"""Debug images of the classical stages (board detection, rectification, crops).

For a photo `<stem>` it writes
    <stem>_detection.jpg  Hough segments (yellow), rough board quad (blue), 8x8 grid
                          (green) and square centres (red), next to the Canny edge map
    <stem>_warp.jpg       rectified board with the square grid drawn on it
    <stem>_squares.jpg    the 64 crops at the chosen scale, as separate tiles
    <stem>_augmented.jpg  (with an augmentation level) the 64 crops as one training
                          step sees them, at the network input size
When no board is found only the detection image is written (segments + edges), which
is the one needed to see why.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from enc_pv_project.augment import geometric, photometric, window
from enc_pv_project.board import (
    BoardDetection,
    detect_board,
    detect_segments,
    square_centers,
)
from enc_pv_project.squares import PAD, SQUARE, slice_squares, warp_padded

GAP = 30  # px between tiles in the crop mosaic
BG = 30  # mosaic background grey level


def detection_view(
    img: np.ndarray,
    segments: np.ndarray,
    edges: np.ndarray,
    det: BoardDetection | None = None,
) -> np.ndarray:
    """Photo with segments, board quad, grid and centres; edge map on the right."""
    vis = img.copy()
    for x1, y1, x2, y2 in segments:
        cv2.line(vis, (x1, y1), (x2, y2), (0, 200, 255), 1)
    if det is not None:
        cv2.polylines(vis, [det.paper.astype(np.int32)], True, (255, 128, 0), 2)
        cv2.polylines(vis, [det.grid.astype(np.int32)], True, (0, 255, 0), 3)
        for x, y in square_centers(det.grid).reshape(-1, 2):
            cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), -1)
    return np.hstack([vis, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)])


def warp_view(big: np.ndarray) -> np.ndarray:
    """A `warp_padded` board with the 9 + 9 grid lines drawn on it."""
    vis = big.copy()
    for i in range(9):
        p = PAD + i * SQUARE
        cv2.line(vis, (p, PAD), (p, PAD + 8 * SQUARE), (0, 255, 0), 2)
        cv2.line(vis, (PAD, p), (PAD + 8 * SQUARE, p), (0, 255, 0), 2)
    return vis


def mosaic(tiles: np.ndarray) -> np.ndarray:
    """Lay out (8, 8, s, s, 3) crops on a grey canvas, GAP px apart."""
    s = tiles.shape[2]
    canvas = np.full((8 * s + 9 * GAP,) * 2 + (3,), BG, np.uint8)
    for r in range(8):
        for c in range(8):
            y, x = GAP + r * (s + GAP), GAP + c * (s + GAP)
            canvas[y : y + s, x : x + s] = tiles[r, c]
    return canvas


def augment_view(
    big: np.ndarray, scale: float, level: str, size: int = 64
) -> np.ndarray:
    """Mosaic of the 64 crops after one random augmentation (as in `SquareDataset`),
    at the network input size, shown enlarged x2."""
    big_scale, side, margin = window(scale)
    tiles = slice_squares(big, big_scale)
    crops = geometric(tiles.reshape(64, *tiles.shape[2:]), side, margin, level)
    x = np.stack(
        [cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA) for c in crops]
    )
    x = photometric(x.astype(np.float32) / 255.0, level)
    x = (x * 255).round().astype(np.uint8).repeat(2, axis=1).repeat(2, axis=2)
    return mosaic(x.reshape(8, 8, *x.shape[1:]))


def visualize_photo(
    photo: Path, out_dir: Path, scale: float, augment: str | None = None
) -> dict[str, np.ndarray]:
    """Write the debug images of one photo to `out_dir`; returns them by name."""
    img = cv2.imread(str(photo))
    if img is None:
        raise ValueError(f"cannot read image {photo}")
    det = detect_board(img)
    if det is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges, segments = detect_segments(gray)
        images = {"detection": detection_view(img, segments, edges)}
    else:
        big = warp_padded(img, det.grid)
        images = {
            "detection": detection_view(img, det.segments, det.edges, det),
            "warp": warp_view(big),
            "squares": mosaic(slice_squares(big, scale)),
        }
        if augment is not None:
            images["augmented"] = augment_view(big, scale, augment)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        cv2.imwrite(str(out_dir / f"{photo.stem}_{name}.jpg"), image)
    return images
