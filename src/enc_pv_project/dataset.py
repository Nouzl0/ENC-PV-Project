"""Square-crop datasets built on the fly from annotated board photos.

Two datasets share one format: a folder of photos, a JSON file photo -> FEN and a
grid cache `grids.json` (photo -> 4 board corners). Board detection and the perspective
warp are slow and do not depend on the crop scale, so both are cached (`grids.json`,
`boards/`). Building a dataset for another `scale` only re-slices the cached boards.

    custom    data/project    grids detected on first use, random 70/30 split
    chessred  data/tmasouris  prepared by `prepare-chessred` (grids stored in standard
                              orientation, official splits)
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

from enc_pv_project.board import detect_board
from enc_pv_project.classes import board_to_grid
from enc_pv_project.squares import MAX_SCALE, SQUARE, slice_squares, warp_padded

JITTER_SCALE = 0.2  # extra window cut around each crop so it can be shifted
BOARD_DIR = "boards"  # cache of warped boards, <image_dir>/boards/<photo name>

# ImageNet statistics, so the same inputs also suit the pretrained ResNet.
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class DatasetConfig:
    image_dir: Path
    annotations: Path | None = (
        None  # photo -> FEN; default <image_dir>/annotations.json
    )
    splits: Path | None = (
        None  # {"train": [...], "val": [...], "test": [...]} of photos
    )
    rotations: int = 2  # 90 deg clockwise turns standard view -> grid order (custom: 2)
    prepared: bool = False  # grids come pre-oriented from `prepare-chessred`
    val_fraction: float = 0.3  # random split only (no splits file)
    seed: int = 0

    def __post_init__(self) -> None:
        self.image_dir = Path(self.image_dir)
        if self.annotations is None:
            self.annotations = self.image_dir / "annotations.json"

    @property
    def grid_cache(self) -> Path:
        return self.image_dir / "grids.json"

    def inference_rotations(self, override: int | None = None) -> int | None:
        """Rotation `predict`/`test` should use; None = detect it automatically."""
        if override is not None:
            return override
        return None if self.prepared else self.rotations


def get_config(
    name: str, image_dir: Path | None = None, rotations: int | None = None
) -> DatasetConfig:
    """Preset "custom" or "chessred"; `image_dir` and `rotations` override defaults."""
    if name == "custom":
        config = DatasetConfig(image_dir or Path("data/project"), rotations=2)
    elif name == "chessred":
        root = image_dir or Path("data/tmasouris")
        config = DatasetConfig(
            root, root / "fens.json", root / "splits.json", rotations=0, prepared=True
        )
    else:
        raise ValueError(f"unknown dataset {name!r}, expected 'custom' or 'chessred'")
    if rotations is not None:
        config.rotations = rotations
    return config


def crops_to_tensor(
    crops: np.ndarray, size: int, augment: bool = False
) -> torch.Tensor:
    """(N, h, w, 3) BGR crops -> normalised (N, 3, size, size) tensor.

    Shared by training and `predict`, so both see identically preprocessed crops.
    `augment` jitters brightness/contrast per crop (training only).
    """
    x = (
        np.stack(
            [cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA) for c in crops]
        ).astype(np.float32)
        / 255.0
    )
    if augment:
        shape = (len(x), 1, 1, 1)
        x = x * np.random.uniform(0.7, 1.3, shape) + np.random.uniform(-0.1, 0.1, shape)
        x = np.clip(x, 0.0, 1.0)
    x = (x[..., ::-1] - _MEAN) / _STD  # BGR -> RGB, normalise
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2), np.float32))


def labels_in_image_order(placement: str, rotations: int) -> np.ndarray:
    """(8, 8) class labels indexed like `squares.cut_squares` output ([row, col] from
    the detected grid's corner 0), parsed from a FEN piece placement.

    `rotations` = how many 90 deg clockwise turns turn the standard view (a8 top-left,
    white at the bottom) into the grid's image order. The custom photos show the board
    from black's side with the grid starting at H1, so rotations=2.
    """
    board = chess.Board(None)  # empty board, so illegal positions are fine
    board.set_board_fen(placement)
    return np.rot90(board_to_grid(board), -rotations).copy()


def load_grids(config: DatasetConfig, names: list[str]) -> dict[str, np.ndarray]:
    """Grid corners (4x2) per photo. Custom set: detects and caches missing ones.

    Prepared datasets never detect here (their grids are oriented by `prepare`);
    photos without a usable grid are simply left out.
    """
    cache: dict[str, list | None] = {}
    if config.grid_cache.exists():
        cache = json.loads(config.grid_cache.read_text("utf-8"))
    missing = [name for name in names if name not in cache]
    if config.prepared:
        if missing:
            print(f"[warn] {len(missing)} photos not prepared yet (prepare-chessred)")
        missing = []
    for name in tqdm(missing, desc="Detecting boards", disable=not missing):
        img = cv2.imread(str(config.image_dir / name))
        det = detect_board(img) if img is not None else None
        cache[name] = det.grid.tolist() if det is not None else None
        if det is None:
            tqdm.write(f"[skip] board not found in {name}")
    if missing:
        config.grid_cache.write_text(json.dumps(cache), encoding="utf-8")
    return {n: np.array(cache[n], np.float32) for n in names if cache.get(n)}


def board_path(image_dir: Path, name: str) -> Path:
    return image_dir / BOARD_DIR / name


def save_board(image_dir: Path, name: str, board: np.ndarray) -> None:
    path = board_path(image_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), board)


def load_board(config: DatasetConfig, name: str, grid: np.ndarray) -> np.ndarray:
    """Warped board of a photo, from the cache (created on first use).

    Delete `<image_dir>/boards` if the detector or `WARP_SIZE` changes.
    """
    path = board_path(config.image_dir, name)
    board = cv2.imread(str(path)) if path.exists() else None
    if board is None:
        board = warp_padded(cv2.imread(str(config.image_dir / name)), grid)
        save_board(config.image_dir, name, board)
    return board


def load_split(config: DatasetConfig, split: str) -> list[str]:
    """Photos of one split, always by photo, never by crop.

    With a splits file (ChessReD): its "train", "val" or "test" list. Without one
    (custom set): a seeded random split into "train" (70%) and "val" (30%).
    """
    annotated = json.loads(config.annotations.read_text("utf-8"))
    if config.splits is not None:
        if not config.splits.exists():
            raise ValueError(f"{config.splits} missing (run prepare-chessred)")
        names = json.loads(config.splits.read_text("utf-8"))[split]
        return sorted(n for n in names if n in annotated)
    if split not in ("train", "val"):
        raise ValueError(f"{config.image_dir} only has a random train/val split")
    names = sorted(annotated)
    random.Random(config.seed).shuffle(names)
    n_val = round(len(names) * config.val_fraction)
    return sorted(names[n_val:] if split == "train" else names[:n_val])


def split_names(config: DatasetConfig) -> tuple[list[str], list[str]]:
    """Train and validation photos."""
    return load_split(config, "train"), load_split(config, "val")


def default_test_split(config: DatasetConfig) -> str:
    """Photos `test` should score: the official test split, else validation."""
    return "test" if config.splits is not None else "val"


class SquareDataset(Dataset):
    """One item per photo: its 64 square crops (64, 3, S, S) and labels (64,).

    Crops are cut at `scale` x square size from the cached warped board. Train mode
    (`augment=True`) shifts each crop window by a few pixels and jitters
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
        self.config, self.size, self.augment = config, size, augment
        annotations = json.loads(config.annotations.read_text("utf-8"))
        grids = load_grids(config, names)
        self.items = [(n, g) for n, g in grids.items() if n in annotations]
        if not self.items:
            raise ValueError("no usable photos (is the dataset prepared?)")
        self.labels = np.concatenate(
            [
                labels_in_image_order(annotations[n], config.rotations).reshape(64)
                for n, _ in self.items
            ]
        )

        # Cut a slightly larger window than needed so the crop can be shifted inside it.
        self.big_scale = min(scale + JITTER_SCALE, MAX_SCALE)
        self.side = round(SQUARE * scale)
        self.margin = (round(SQUARE * self.big_scale) - self.side) // 2  # max shift, px

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        name, grid = self.items[i]
        tiles = slice_squares(load_board(self.config, name, grid), self.big_scale)
        # The centred crop starts `margin` px into the larger window; training moves it.
        offsets = np.full((64, 2), self.margin)
        if self.augment:
            offsets += np.random.randint(-self.margin, self.margin + 1, (64, 2))
        crops = np.stack(
            [
                tile[y : y + self.side, x : x + self.side]
                for tile, (y, x) in zip(
                    tiles.reshape(64, *tiles.shape[2:]), offsets, strict=True
                )
            ]
        )
        if self.augment:
            # Random quarter turns: at inference the board can face any way (the grid
            # starts at an arbitrary corner), so crops must not depend on it.
            turns = np.random.randint(0, 4, 64)
            crops = np.stack(
                [np.rot90(c, k) for c, k in zip(crops, turns, strict=True)]
            )
        return (
            crops_to_tensor(crops, self.size, self.augment),
            torch.from_numpy(self.labels[i * 64 : (i + 1) * 64]),
        )
