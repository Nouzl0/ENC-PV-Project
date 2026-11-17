"""Visual test: cut the 64 individual squares out of a detected board.

Usage (from the project root)
    .venv/Scripts/python.exe scripts/test_squares.py                  # 4 random images
    .venv/Scripts/python.exe scripts/test_squares.py data/0/G000_IMG000.jpg --show
    .venv/Scripts/python.exe scripts/test_squares.py --save-squares   # also writes each square

For every image it writes two pictures:
    <name>_centers.jpg  the photo with the grid outline and the 64 square centers
    <name>_squares.jpg  the 64 crops as separate tiles with wide gaps
Each crop is centered on its square and --scale x larger (default 1.2) so pieces
that overhang the square are still captured.
With --show these open as two windows.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from enc_pv_project.board import detect_board, square_centers
from enc_pv_project.squares import DEFAULT_SCALE, cut_squares

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GAP = 30  # px between squares in the mosaic (wide so they read as separate tiles)
BG = 30  # mosaic background grey level


def mosaic(squares: np.ndarray) -> np.ndarray:
    """Lay the squares out on a grey canvas with GAP px between them."""
    s = squares.shape[2]
    size = 8 * s + 9 * GAP
    canvas = np.full((size, size, 3), BG, np.uint8)
    for r in range(8):
        for c in range(8):
            y, x = GAP + r * (s + GAP), GAP + c * (s + GAP)
            canvas[y : y + s, x : x + s] = squares[r, c]
            cv2.rectangle(canvas, (x - 1, y - 1), (x + s, y + s), (0, 200, 255), 1)
    return canvas


def centers_view(img: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The original photo with the grid outline and the 64 square centers."""
    vis = img.copy()
    cv2.polylines(vis, [grid.astype(np.int32)], True, (0, 255, 0), 3)
    for x, y in square_centers(grid).reshape(-1, 2):
        cv2.circle(vis, (int(x), int(y)), 6, (0, 0, 255), -1)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", type=Path, help="default: random from data/")
    ap.add_argument("-n", type=int, default=4, help="random image count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    ap.add_argument("--show", action="store_true", help="any key = next, q = quit")
    ap.add_argument("--save-squares", action="store_true", help="write all 64 crops")
    ap.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_SCALE,
        help=f"crop size / square size (default {DEFAULT_SCALE})",
    )
    args = ap.parse_args()

    paths = args.images
    if not paths:
        all_imgs = sorted(DATA_DIR.rglob("*.jpg"))
        random.Random(args.seed).shuffle(all_imgs)
        paths = all_imgs[: args.n]

    args.out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[skip] cannot read {p}")
            continue
        det = detect_board(img)
        if det is None:
            print(f"[FAIL] {p.name}: no board found")
            continue

        squares = cut_squares(img, det.grid, args.scale)
        sheet = mosaic(squares)
        centers = centers_view(img, det.grid)
        cv2.imwrite(str(args.out / f"{p.stem}_centers.jpg"), centers)
        cv2.imwrite(str(args.out / f"{p.stem}_squares.jpg"), sheet)
        if args.save_squares:
            sq_dir = args.out / f"{p.stem}_squares"
            sq_dir.mkdir(exist_ok=True)
            for r in range(8):
                for c in range(8):
                    cv2.imwrite(str(sq_dir / f"r{r}c{c}.png"), squares[r, c])
        print(f"[ ok ] {p.name}: 64 squares of {squares.shape[2]}px")

        if args.show:
            cv2.imshow("1: board with square centers", centers)
            cv2.imshow("2: separated squares", cv2.resize(sheet, (900, 900)))
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
