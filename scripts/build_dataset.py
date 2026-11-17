"""Cut every annotated photo into 64 labelled square crops.

Usage (from the project root)
    .venv/Scripts/python.exe scripts/build_dataset.py
    .venv/Scripts/python.exe scripts/build_dataset.py --scale 1.4 --train-until 50

Reads  data/project/<n>.jpeg + data/project/annotations.json  (file -> FEN placement)
Writes data/squares/<class>/<image>_<square>.png   one folder per class
       data/squares/manifest.csv                   image,square,label,split,path
       data/squares/qa/<image>.jpg                 crops with labels, for eyeballing

Orientation: `cut_squares` returns crops in image order, [row, col] from the
detected grid's corner 0. In the custom photos that corner is H1 (board seen from
black's side, A8 bottom-right), so crop [r, c] is square file 7-c, rank r+1.
`--rotations k` rotates the 8x8 grid k x 90 deg clockwise first if a dataset differs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from enc_pv_project.board import detect_board
from enc_pv_project.squares import DEFAULT_SCALE, cut_squares

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "project"
OUT_DIR = ROOT / "data" / "squares"

CLASS_NAMES = {
    "p": "b_pawn", "r": "b_rook", "n": "b_knight", "b": "b_bishop",
    "q": "b_queen", "k": "b_king",
    "P": "w_pawn", "R": "w_rook", "N": "w_knight", "B": "w_bishop",
    "Q": "w_queen", "K": "w_king",
}  # fmt: skip
EMPTY = "empty"


def parse_fen(placement: str) -> dict[str, str]:
    """FEN piece placement -> {'a8': 'r', ...} for occupied squares."""
    pieces = {}
    for i, row in enumerate(placement.split("/")):
        file = 0
        for ch in row:
            if ch.isdigit():
                file += int(ch)
            else:
                pieces["abcdefgh"[file] + str(8 - i)] = ch
                file += 1
    return pieces


def square_name(row: int, col: int) -> str:
    """Crop index in image order -> chess square (custom photos: corner 0 = H1)."""
    return "abcdefgh"[7 - col] + str(row + 1)


def qa_sheet(crops: np.ndarray, labels: list[list[str]]) -> np.ndarray:
    """8x8 tile sheet with the label drawn on every crop."""
    s = crops.shape[2]
    sheet = np.zeros((8 * s, 8 * s, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            tile = crops[r, c].copy()
            lab = labels[r][c]
            color = (0, 200, 0) if lab == EMPTY else (0, 0, 255)
            cv2.putText(tile, "." if lab == EMPTY else lab, (3, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)  # fmt: skip
            cv2.rectangle(tile, (0, 0), (s - 1, s - 1), (90, 90, 90), 1)
            sheet[r * s : (r + 1) * s, c * s : (c + 1) * s] = tile
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    ap.add_argument("--rotations", type=int, default=0, help="extra 90deg grid turns")
    ap.add_argument("--train-until", type=int, default=50,
                    help="images 1..N are 'train', the rest 'test' (contiguous blocks)")  # fmt: skip
    args = ap.parse_args()

    annotations = json.loads((SRC_DIR / "annotations.json").read_text("utf-8"))
    (OUT_DIR / "qa").mkdir(parents=True, exist_ok=True)
    rows, failed = [], []

    for name, fen in sorted(annotations.items(), key=lambda kv: int(kv[0].split(".")[0])):
        stem = Path(name).stem
        img = cv2.imread(str(SRC_DIR / name))
        det = detect_board(img) if img is not None else None
        if det is None:
            failed.append(name)
            continue
        crops = cut_squares(img, det.grid, args.scale)
        crops = np.rot90(crops, -args.rotations, axes=(0, 1)) if args.rotations else crops
        pieces = parse_fen(fen)
        split = "train" if int(stem) <= args.train_until else "test"
        labels = [[EMPTY] * 8 for _ in range(8)]
        for r in range(8):
            for c in range(8):
                sq = square_name(r, c)
                label = CLASS_NAMES[pieces[sq]] if sq in pieces else EMPTY
                labels[r][c] = label
                path = OUT_DIR / label / f"{stem}_{sq}.png"
                path.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(path), crops[r, c])
                rows.append([stem, sq, label, split, path.relative_to(OUT_DIR).as_posix()])
        cv2.imwrite(str(OUT_DIR / "qa" / f"{stem}.jpg"), qa_sheet(crops, labels))

    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "square", "label", "split", "path"])
        w.writerows(rows)

    counts: dict[str, int] = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    print(f"{len(rows)} crops from {len(annotations) - len(failed)} images -> {OUT_DIR}")
    print("per class:", dict(sorted(counts.items())))
    if failed:
        print("board detection failed:", failed)


if __name__ == "__main__":
    main()
