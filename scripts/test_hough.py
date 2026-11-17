"""Demo / visual test for enc_pv_project.board.

Usage (from the project root)
    .venv/Scripts/python.exe scripts/test_hough.py                 # 8 random images
    .venv/Scripts/python.exe scripts/test_hough.py data/0/G000_IMG000.jpg --show
    .venv/Scripts/python.exe scripts/test_hough.py -n 20 --out scripts/out

For every image it writes <name>_debug.jpg (segments, board quads, square
centers) and <name>_warp.jpg (rectified board) to the output directory.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from enc_pv_project.board import (
    WARP_SIZE,
    BoardDetection,
    detect_board,
    square_centers,
    warp_board,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_debug(img: np.ndarray, det: BoardDetection | None, segs, edges) -> np.ndarray:
    """Segments (yellow), paper quad (blue), grid quad (green), centers (red)."""
    vis = img.copy()
    for x1, y1, x2, y2 in segs:
        cv2.line(vis, (x1, y1), (x2, y2), (0, 200, 255), 1)
    if det is not None:
        cv2.polylines(vis, [det.paper.astype(np.int32)], True, (255, 128, 0), 2)
        cv2.polylines(vis, [det.grid.astype(np.int32)], True, (0, 255, 0), 3)
        for x, y in square_centers(det.grid).reshape(-1, 2):
            cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), -1)
    return np.hstack([vis, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)])


def make_warp(img: np.ndarray, det: BoardDetection) -> np.ndarray:
    """Top-down board with the 64 square centers drawn at their known positions."""
    warp = warp_board(img, det.grid)
    step = WARP_SIZE / 8
    for r in range(8):
        for c in range(8):
            p = (int((c + 0.5) * step), int((r + 0.5) * step))
            cv2.circle(warp, p, 5, (0, 0, 255), -1)
    return warp


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", type=Path, help="default: random from data/")
    ap.add_argument("-n", type=int, default=8, help="random image count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    ap.add_argument("--show", action="store_true", help="any key = next, q = quit")
    args = ap.parse_args()

    paths = args.images
    if not paths:
        all_imgs = sorted(DATA_DIR.rglob("*.jpg"))
        random.Random(args.seed).shuffle(all_imgs)
        paths = all_imgs[: args.n]

    args.out.mkdir(parents=True, exist_ok=True)
    found = 0
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[skip] cannot read {p}")
            continue
        det = detect_board(img)
        segs = det.segments if det else np.empty((0, 4), np.int32)
        edges = det.edges if det else np.zeros(img.shape[:2], np.uint8)
        debug_img = make_debug(img, det, segs, edges)
        cv2.imwrite(str(args.out / f"{p.stem}_debug.jpg"), debug_img)

        warp = None
        if det is None:
            print(f"[FAIL] {p.name}: no board found")
        else:
            found += 1
            warp = make_warp(img, det)
            cv2.imwrite(str(args.out / f"{p.stem}_warp.jpg"), warp)
            print(f"[ ok ] {p.name}: grid={det.grid.round().astype(int).tolist()}")

        if args.show:
            cv2.imshow("debug", cv2.resize(debug_img, None, fx=0.6, fy=0.6))
            if warp is not None:
                cv2.imshow("warped board", warp)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
    print(f"\n{found}/{len(paths)} boards found. Output in {args.out}")


if __name__ == "__main__":
    main()
