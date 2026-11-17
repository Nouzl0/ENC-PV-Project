"""Square-crop dataset built on the fly from annotated board photos.

Board detection is slow and does not depend on the crop scale, so the grid of every
image is detected once and cached in `<image_dir>/grids.json`. After that, building a
dataset for another `scale` only re-cuts the crops, which is what lets scales be
compared run to run.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import chess
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from enc_pv_project.board import WARP_SIZE, detect_board
from enc_pv_project.classes import piece_class
from enc_pv_project.squares import MAX_SCALE, cut_squares

SQUARE = WARP_SIZE // 8  # px of one square in the warped board
JITTER_SCALE = 0.2  # extra window cut around each crop so it can be shifted

# ImageNet statistics, so the same inputs also suit the pretrained ResNet.
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class DatasetConfig:
    image_dir: Path
    annotations: Path | None = None  # default: <image_dir>/annotations.json
    rotations: int = 2  # 90 deg clockwise turns standard view -> grid order (custom: 2)
    val_fraction: float = 0.3
    seed: int = 0

    def __post_init__(self) -> None:
        self.image_dir = Path(self.image_dir)
        if self.annotations is None:
            self.annotations = self.image_dir / "annotations.json"

    @property
    def grid_cache(self) -> Path:
        return self.image_dir / "grids.json"


def labels_in_image_order(placement: str, rotations: int) -> np.ndarray:
    """(8, 8) class labels indexed like `squares.cut_squares` output ([row, col] from
    the detected grid's corner 0), parsed from a FEN piece placement.

    `rotations` = how many 90 deg clockwise turns turn the standard view (a8 top-left,
    white at the bottom) into the grid's image order. The custom photos show the board
    from black's side with the grid starting at H1, so rotations=2.
    """
    board = chess.Board(None)  # empty board, so illegal positions are fine
    board.set_board_fen(placement)
    grid = np.zeros((8, 8), np.int64)
    for square, piece in board.piece_map().items():
        row, col = 7 - chess.square_rank(square), chess.square_file(square)
        grid[row, col] = piece_class(piece)
    return np.rot90(grid, -rotations).copy()


def load_grids(config: DatasetConfig, names: list[str]) -> dict[str, np.ndarray]:
    """Grid corners (4x2) per image; detects and caches the ones not yet cached."""
    cache: dict[str, list | None] = {}
    if config.grid_cache.exists():
        cache = json.loads(config.grid_cache.read_text("utf-8"))
    missing = [name for name in names if name not in cache]
    for name in tqdm(missing, desc="Detecting boards", disable=not missing):
        img = cv2.imread(str(config.image_dir / name))
        det = detect_board(img) if img is not None else None
        cache[name] = det.grid.tolist() if det is not None else None
        if det is None:
            tqdm.write(f"[skip] board not found in {name}")
    if missing:
        config.grid_cache.write_text(json.dumps(cache), encoding="utf-8")
    return {n: np.array(cache[n], np.float32) for n in names if cache.get(n)}


def split_names(config: DatasetConfig) -> tuple[list[str], list[str]]:
    """Seeded 70/30 (by default) train/validation split by image, never by crop."""
    names = sorted(json.loads(config.annotations.read_text("utf-8")))
    random.Random(config.seed).shuffle(names)
    n_val = round(len(names) * config.val_fraction)
    return sorted(names[n_val:]), sorted(names[:n_val])


class SquareDataset(Dataset):
    """All 64 squares of every image in `names`, cut at crop-size = `scale` x square.

    Train mode (`augment=True`) shifts the crop window by a few pixels and jitters
    brightness/contrast; eval mode takes the centred crop unchanged.
    """

    def __init__(
        self,
        config: DatasetConfig,
        names: list[str],
        scale: float,
        size: int = 64,
        augment: bool = False,
    ) -> None:
        if not 1.0 <= scale <= MAX_SCALE:
            raise ValueError(f"scale must be between 1 and {MAX_SCALE}, got {scale}")
        self.size, self.augment = size, augment
        annotations = json.loads(config.annotations.read_text("utf-8"))
        grids = load_grids(config, names)

        # Cut a slightly larger window than needed so the crop can be shifted inside it.
        big_scale = min(scale + JITTER_SCALE, MAX_SCALE)
        self.side = round(SQUARE * scale)
        self.margin = (round(SQUARE * big_scale) - self.side) // 2  # max shift in px

        crops, labels = [], []
        for name, grid in tqdm(grids.items(), desc="Cutting crops", leave=False):
            img = cv2.imread(str(config.image_dir / name))
            tiles = cut_squares(img, grid, big_scale)  # (8, 8, big, big, 3)
            lab = labels_in_image_order(annotations[name], config.rotations)
            crops.append(tiles.reshape(64, *tiles.shape[2:]))
            labels.append(lab.reshape(64))
        self.crops = np.concatenate(crops)
        self.labels = np.concatenate(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        # The centred crop starts `margin` px into the larger window.
        y = x = self.margin
        if self.augment:
            y += random.randint(-self.margin, self.margin)
            x += random.randint(-self.margin, self.margin)
        crop = self.crops[i][y : y + self.side, x : x + self.side]
        crop = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)

        crop = crop.astype(np.float32) / 255.0
        if self.augment:
            crop = crop * random.uniform(0.7, 1.3) + random.uniform(-0.1, 0.1)
            crop = np.clip(crop, 0.0, 1.0)
        crop = (crop[..., ::-1] - _MEAN) / _STD  # BGR -> RGB, normalise
        tensor = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1)))
        return tensor, int(self.labels[i])
