"""Photo -> chess position with a trained square classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess
import cv2
import numpy as np
import torch

from enc_pv_project.board import detect_board
from enc_pv_project.classes import grid_to_board
from enc_pv_project.dataset import crops_to_tensor
from enc_pv_project.model import build_model, pick_device
from enc_pv_project.orientation import auto_rotations
from enc_pv_project.squares import cut_squares


@dataclass
class Classifier:
    model: torch.nn.Module
    device: torch.device
    scale: float  # crop scale the model was trained with
    size: int  # input size the model was trained with


def load_classifier(checkpoint: Path) -> Classifier:
    """Load a checkpoint written by `train`; load once and reuse for many photos."""
    ckpt = torch.load(checkpoint, map_location="cpu")
    device = pick_device()
    model = build_model(ckpt["model"])
    model.load_state_dict(ckpt["state_dict"])
    return Classifier(model.to(device).eval(), device, ckpt["scale"], ckpt["size"])


@dataclass
class Position:
    board: chess.Board  # recognised position
    rotations: int  # 90 deg turns from the grid's image order to the standard view
    scores: np.ndarray  # (8, 8, 13) class probabilities, standard view


def classify_squares(
    img: np.ndarray, grid: np.ndarray, clf: Classifier, rotations: int | None = None
) -> Position:
    """Classify the 64 squares of a detected `grid` (corners from `detect_board`).

    `rotations`: 90 deg clockwise turns from the standard view (a8 top-left) to the
    grid's image order (custom photos: 2). None = find it automatically, for photos
    taken from any side (see `orientation.auto_rotations`).
    """
    tiles = cut_squares(img, grid, clf.scale)  # (8, 8, side, side, 3)
    batch = crops_to_tensor(tiles.reshape(64, *tiles.shape[2:]), clf.size)
    with torch.no_grad():
        logits = clf.model(batch.to(clf.device))
    labels = logits.argmax(1).cpu().numpy().reshape(8, 8)
    scores = logits.softmax(1).float().cpu().numpy().reshape(8, 8, -1)

    if rotations is None:
        rotations = auto_rotations(tiles, labels)
    # Inverse of dataset.labels_in_image_order: image order -> standard view.
    return Position(
        grid_to_board(np.rot90(labels, rotations)),
        rotations,
        np.rot90(scores, rotations),
    )


def predict_photo(photo: Path, clf: Classifier, rotations: int | None) -> chess.Board:
    """Detect the board in `photo` and return its position (see `classify_squares`).

    Raises ValueError if the image cannot be read or no board is found.
    """
    img = cv2.imread(str(photo))
    if img is None:
        raise ValueError(f"cannot read image {photo}")
    det = detect_board(img)
    if det is None:
        raise ValueError(f"board not found in {photo}")
    return classify_squares(img, det.grid, clf, rotations).board
