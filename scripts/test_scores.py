"""Class probabilities of every square on the full ChessReD test split.

Runs detection, orientation and classification on the photos of
`runs/test_chessred_full/results.csv` (written by `test_full_chessred.py`) and stores,
per photo, the true and predicted class of the 64 squares and the 13 class
probabilities, in the standard view (a8, b8, ..., h1). Precision, recall, F1 and the
ROC curves of the report are computed from this file (tools/facts.py,
tools/figures.py). Stops if a prediction differs from `results.csv`.

    uv run python scripts/test_scores.py [--checkpoint CKPT]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import chess
import cv2
import numpy as np
from tqdm import tqdm

from enc_pv_project.board import detect_board
from enc_pv_project.classes import board_to_grid
from enc_pv_project.predict import classify_squares, load_classifier

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "tmasouris")
    ap.add_argument(
        "--checkpoint", type=Path, default=ROOT / "runs" / "tmasouris_cnn_s1.2_seed0.pt"
    )
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "test_chessred_full")
    args = ap.parse_args()

    with (args.run / "results.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    clf = load_classifier(args.checkpoint)
    names, truth, pred, scores = [], [], [], []
    for row in tqdm(rows, unit="photo"):
        img = cv2.imread(str(args.data / row["image"]))
        det = detect_board(img)
        position = classify_squares(img, det.grid, clf)
        if position.board.board_fen() != row["pred_fen"]:
            raise SystemExit(f"{row['image']}: prediction differs from results.csv")
        true_board = chess.Board(None)
        true_board.set_board_fen(row["true_fen"])
        names.append(row["image"])
        truth.append(board_to_grid(true_board).ravel())
        pred.append(board_to_grid(position.board).ravel())
        scores.append(position.scores.reshape(64, -1))
    np.savez_compressed(
        args.run / "scores.npz",
        names=np.array(names),
        truth=np.array(truth, np.int8),
        pred=np.array(pred, np.int8),
        scores=np.array(scores, np.float16),
    )
    print(f"{len(names)} photos -> {args.run / 'scores.npz'}")


if __name__ == "__main__":
    main()
