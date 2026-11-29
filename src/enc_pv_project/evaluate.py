"""Whole-system test: photos with known FENs -> predicted FENs -> accuracy report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import chess
import chess.svg
import numpy as np
from tqdm import tqdm

from enc_pv_project.classes import NUM_CLASSES, accuracies, board_to_grid
from enc_pv_project.dataset import DatasetConfig, load_split
from enc_pv_project.plots import plot_confusion
from enc_pv_project.predict import load_classifier, predict_photo

WORST_SVGS = 5  # how many of the worst predictions get an SVG with wrong squares marked


def evaluate(
    config: DatasetConfig,
    checkpoint: Path,
    rotations: int | None,
    out_dir: Path,
    split: str,
) -> dict[str, float]:
    """Run the full pipeline on the photos of a dataset and compare with the true FENs.

    Photos are the dataset's `split` (see `dataset.load_split`).
    `rotations` None = detect the board orientation automatically.
    Images where no board is found count as an exact-board miss and are left out of the
    square statistics. Writes `results.csv`, `confusion.png` and SVGs of the worst
    predictions (wrong squares in red) to `out_dir`.
    """
    annotations = json.loads(config.annotations.read_text("utf-8"))
    annotations = {n: annotations[n] for n in load_split(config, split)}
    classifier = load_classifier(checkpoint)
    out_dir.mkdir(parents=True, exist_ok=True)

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)  # rows = truth, cols = pred
    rows, predictions = [], []
    for name, fen in tqdm(sorted(annotations.items()), desc="Testing", unit="photo"):
        row = {"image": name, "true_fen": fen, "pred_fen": "", "wrong": ""}
        rows.append(row)
        try:
            pred = predict_photo(config.image_dir / name, classifier, rotations)
        except ValueError as err:
            tqdm.write(f"[fail] {err}")
            row["status"] = "no board"
            continue
        truth = chess.Board(None)
        truth.set_board_fen(fen)
        t, p = board_to_grid(truth).ravel(), board_to_grid(pred).ravel()
        np.add.at(cm, (t, p), 1)
        wrong = [chess.SQUARES_180[i] for i in np.flatnonzero(t != p)]
        row.update(pred_fen=pred.board_fen(), wrong=len(wrong), status="ok")
        predictions.append((len(wrong), name, pred, wrong))

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["image", "true_fen", "pred_fen", "wrong", "status"])
        writer.writeheader()
        writer.writerows(rows)
    plot_confusion(cm, out_dir / "confusion.png")
    worst = sorted((p for p in predictions if p[0]), key=lambda p: -p[0])[:WORST_SVGS]
    for _, name, pred, wrong in worst:
        svg = chess.svg.board(pred, fill={square: "#ff000080" for square in wrong})
        (out_dir / f"worst_{Path(name).stem}.svg").write_text(svg, encoding="utf-8")

    n_images, n_tested = len(annotations), len(predictions)
    square_acc, piece_acc = accuracies(cm)
    return {
        "images": n_images,
        "no_board": n_images - n_tested,
        "exact_board": sum(c == 0 for c, *_ in predictions) / max(n_images, 1),
        "square_acc": square_acc,
        "piece_acc": piece_acc,
        "wrong_per_image": sum(c for c, *_ in predictions) / max(n_tested, 1),
    }
