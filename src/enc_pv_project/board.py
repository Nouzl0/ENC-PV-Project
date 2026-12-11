"""Chessboard detection: find the 8x8 playing grid in a photo.

Pipeline
    gray -> Canny -> HoughLinesP -> densest cluster of segments = board region
    -> convex hull -> rough 4-corner "paper" quad -> warp -> fit a comb of
    9+9 evenly spaced grid lines -> corners of the 8x8 square grid itself.

Everything downstream (square centers, crops, classification) hangs off
`BoardDetection.grid`, the 4 image-space corners of the playing squares.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WARP_SIZE = 800


@dataclass
class BoardDetection:
    paper: np.ndarray  # 4x2 rough quad around the whole board (incl. border)
    grid: np.ndarray  # 4x2 corners of the 8x8 playing squares, image coordinates
    segments: np.ndarray  # Nx4 Hough segments (debug)
    edges: np.ndarray  # Canny edge map (debug)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise starting at the top-left-most one."""
    pts = pts.reshape(4, 2).astype(np.float32)
    # Sort by angle around the centroid (works for boards rotated ~45 deg, where
    # the sum/diff trick picks the same point twice), then start at top-left.
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def detect_segments(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canny + probabilistic Hough. Returns (edges, segments Nx4)."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=int(0.04 * max(h, w)),
        maxLineGap=int(0.01 * max(h, w)),
    )
    if lines is None:
        return edges, np.empty((0, 4), dtype=np.int32)
    # OpenCV 4 returns Nx1x4, OpenCV 5 returns Nx4.
    return edges, lines.reshape(-1, 4).astype(np.int32)


def _board_mask(segs: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The board is where Hough segments are densest (the grid has 18 lines)."""
    h, w = shape
    density = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in segs:
        cv2.line(density, (x1, y1), (x2, y2), 255, 3)
    # Just wide enough to bridge neighbouring grid lines (~1 square apart), but
    # not the gap between the board and the carpet / spare pieces.
    k = int(0.03 * max(h, w)) | 1
    density = cv2.dilate(density, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, _, _ = cv2.connectedComponentsWithStats(density)
    if n <= 1:
        return np.zeros_like(density)
    # Prefer the component that holds the most segment length, not just the biggest:
    # each segment votes with its length for the component under its midpoint.
    x1, y1, x2, y2 = segs.T
    owner = labels[(y1 + y2) // 2, (x1 + x2) // 2]
    length = np.hypot(x2 - x1, y2 - y1)
    best = int(np.bincount(owner, weights=length, minlength=n)[1:].argmax()) + 1
    return (labels == best).astype(np.uint8) * 255


def _quad_from_mask(mask: np.ndarray) -> np.ndarray | None:
    """Fit a 4-corner polygon to the convex hull of the board region."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.1, 37):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return order_corners(quad)


def _fit_comb(profile: np.ndarray) -> tuple[int, int]:
    """Find start a and length L so 9 evenly spaced lines a + i*L/8 sit on peaks.

    Score = mean edge energy on the 9 lines minus mean energy halfway between them.
    """
    n = len(profile)
    p = cv2.GaussianBlur(profile.astype(np.float32).reshape(1, -1), (0, 0), 2).ravel()
    p = p / (p.max() + 1e-6)
    # Tolerate ~3px drift on the lines.
    p_peak = cv2.dilate(p.reshape(1, -1), np.ones((1, 7), np.uint8)).ravel()
    i9 = np.arange(9) / 8
    i8 = (np.arange(8) + 0.5) / 8
    best, best_score = (0, n - 1), -1e9
    for length in range(int(0.5 * n), n, 4):
        # all starts a at once; the first best (a, length) wins, as in a plain loop
        a = np.arange(0, n - length, 2)
        if len(a) == 0:
            continue
        teeth = p_peak[np.round(a[:, None] + i9 * length).astype(int).clip(0, n - 1)]
        gaps = p[np.round(a[:, None] + i8 * length).astype(int).clip(0, n - 1)]
        score = teeth.mean(axis=1) - gaps.mean(axis=1)
        i = int(score.argmax())
        if score[i] > best_score:
            best, best_score = (int(a[i]), length), score[i]
    return best


def _unit_square() -> np.ndarray:
    s = WARP_SIZE - 1
    return np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)


def warp_board(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Top-down WARP_SIZE x WARP_SIZE view of the quad `corners`."""
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), _unit_square())
    return cv2.warpPerspective(img, m, (WARP_SIZE, WARP_SIZE))


def _refine_to_grid(img: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Turn the rough 'paper' quad into the corners of the 8x8 square grid itself."""
    coarse = warp_board(img, paper)
    g = cv2.GaussianBlur(cv2.cvtColor(coarse, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    col = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)).sum(axis=0)  # vertical lines
    row = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)).sum(axis=1)  # horizontal
    ax, lx = _fit_comb(col)
    ay, ly = _fit_comb(row)
    grid = np.array(
        [[ax, ay], [ax + lx, ay], [ax + lx, ay + ly], [ax, ay + ly]], dtype=np.float32
    )
    inv = cv2.getPerspectiveTransform(_unit_square(), paper.astype(np.float32))
    return cv2.perspectiveTransform(grid[None], inv)[0]


def detect_board(img: np.ndarray) -> BoardDetection | None:
    """Find the 8x8 playing grid in a BGR image, or None if no board is found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges, segs = detect_segments(gray)
    mask = _board_mask(segs, gray.shape)
    paper = _quad_from_mask(mask) if mask.any() else None
    if paper is None:
        return None
    return BoardDetection(paper, _refine_to_grid(img, paper), segs, edges)


def square_centers(grid: np.ndarray) -> np.ndarray:
    """Image-space centers of the 64 squares, shape (8, 8, 2) indexed [row, col].

    `grid` is the 4x2 corner array (top-left, top-right, bottom-right,
    bottom-left). Row 0 / col 0 is the square at corner 0, i.e. squares are
    indexed in image order. Mapping them to chess squares (a1..h8) needs the
    orientation step and is not done here.
    """
    unit = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32)
    h = cv2.getPerspectiveTransform(unit, grid.astype(np.float32))
    cols, rows = np.meshgrid(np.arange(8) + 0.5, np.arange(8) + 0.5)
    pts = np.stack([cols, rows], axis=-1).reshape(1, -1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts, h)[0].reshape(8, 8, 2)
