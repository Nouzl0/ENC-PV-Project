"""Convert ChessReD (COCO annotations) to the photo -> FEN format used by the CLI.

Writes, next to the photos in `root` (default data/tmasouris):
    fens.json    photo name -> FEN piece placement (built from the piece annotations)
    splits.json  {"train": [...], "val": [...], "test": [...]} photo names
    grids.json   photo name -> 4 board corners, ordered a8, h8, h1, a1 (standard view),
                 or null when no usable grid was found
    boards/      cached top-down warps of every usable photo

The orientation of each detected grid is not taken from the dataset's own corner
labels (only 2k of 10.8k photos have them). Instead the bounding box of every piece is
projected onto the detected grid, and the rotation whose squares agree with the
annotated chess squares wins.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import chess
import cv2
import numpy as np
from tqdm import tqdm

from enc_pv_project.board import detect_board
from enc_pv_project.dataset import save_board
from enc_pv_project.squares import warp_padded

MIN_MATCH = 0.6  # share of pieces that must land in the right square to trust a grid
SAVE_EVERY = 100  # write grids.json this often, so an interrupted run can resume
PIECE_LETTERS = "PRNBQKprnbqk"  # ChessReD category_id 0..11
BASE_HEIGHT = 0.9  # a piece's base sits at 90% of its bounding box height


def pieces_to_fen(pieces: list[dict]) -> str:
    board = chess.Board(None)
    for p in pieces:
        square = chess.parse_square(p["chessboard_position"])
        board.set_piece_at(
            square, chess.Piece.from_symbol(PIECE_LETTERS[p["category_id"]])
        )
    return board.board_fen()


def _orientation(
    grid: np.ndarray, pieces: list[dict], scale: float
) -> tuple[int, float]:
    """Best rotation k (0..3) for `grid` and the share of pieces that agree with it.

    k is the number of 90 deg clockwise turns from the standard view to the grid's image
    order, as in `dataset.labels_in_image_order`. `scale` = photo width on disk / width
    the bounding boxes were annotated at (the photos here are downscaled).
    """
    unit = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
    homography = cv2.getPerspectiveTransform(grid.astype(np.float32), unit)
    bases = scale * np.array(
        [
            [x + w / 2, y + BASE_HEIGHT * h]
            for x, y, w, h in (p["bbox"] for p in pieces)
        ],
        np.float32,
    )
    uv = cv2.perspectiveTransform(bases.reshape(1, -1, 2), homography)[0]
    cells = np.floor(uv).astype(int)  # (n, 2) as (col, row) in the grid's image order
    inside = ((cells >= 0) & (cells < 8)).all(axis=1)
    found = cells[:, 1] * 8 + cells[:, 0]

    # Row-major standard-view index (a8 = 0, h1 = 63) of each annotated square.
    standard = np.array(
        [
            chess.SQUARES_180.index(chess.parse_square(p["chessboard_position"]))
            for p in pieces
        ]
    )
    index = np.arange(64).reshape(8, 8)
    scores = []
    for k in range(4):
        # Same turn as dataset.labels_in_image_order; argsort inverts it to
        # "standard-view square -> cell in image order".
        image_cell = np.argsort(np.rot90(index, -k).ravel())
        scores.append(float(np.mean(inside & (found == image_cell[standard]))))
    best = int(np.argmax(scores))
    return best, scores[best]


def _prepare_photo(
    root: Path, name: str, pieces: list[dict], width: int, stats: Counter
) -> list | None:
    """Corners of one photo in standard order (and its cached warp), or None.

    `width` is the photo's width in the annotations (boxes use those pixel units).
    Only the ChessReD2K photos have piece bounding boxes; the others are skipped
    before the (slow) detection.
    """
    if not pieces or any("bbox" not in p for p in pieces):
        stats["no piece boxes"] += 1
        return None
    img = cv2.imread(str(root / name))
    if img is None:
        stats["unreadable"] += 1
        return None
    det = detect_board(img)
    if det is None:
        stats["no board found"] += 1
        return None
    k, match = _orientation(det.grid, pieces, img.shape[1] / width)
    if match < MIN_MATCH:
        stats["orientation unclear"] += 1
        return None
    grid = np.roll(det.grid, -k, axis=0)  # corner 0 becomes a8
    save_board(root, name, warp_padded(img, grid))
    stats["ok"] += 1
    return grid.tolist()


def prepare_chessred(root: Path, subset: str = "2k") -> None:
    """Convert the ChessReD annotations in `root` (subset: "2k" or "full")."""
    coco = json.loads((root / "annotations.json").read_text("utf-8"))
    names_by_id = {i["id"]: i["path"].removeprefix("images/") for i in coco["images"]}
    widths = {names_by_id[i["id"]]: i["width"] for i in coco["images"]}
    splits = coco["splits"]["chessred2k"] if subset == "2k" else coco["splits"]
    split_names = {
        s: sorted(names_by_id[i] for i in splits[s]["image_ids"])
        for s in ("train", "val", "test")
    }
    names = sorted({n for ns in split_names.values() for n in ns})

    pieces: dict[str, list[dict]] = defaultdict(list)
    for p in coco["annotations"]["pieces"]:
        pieces[names_by_id[p["image_id"]]].append(p)
    fens = {n: pieces_to_fen(pieces[n]) for n in names}
    (root / "fens.json").write_text(json.dumps(fens), encoding="utf-8")
    (root / "splits.json").write_text(json.dumps(split_names), encoding="utf-8")

    grids_file = root / "grids.json"
    grids: dict[str, list | None] = {}
    if grids_file.exists():  # resume: photos done in an earlier run are kept
        grids = json.loads(grids_file.read_text("utf-8"))
    todo = [n for n in names if n not in grids]
    stats: Counter = Counter()
    for i, name in enumerate(tqdm(todo, desc="Preparing photos", unit="photo"), 1):
        grids[name] = _prepare_photo(root, name, pieces[name], widths[name], stats)
        if i % SAVE_EVERY == 0:
            grids_file.write_text(json.dumps(grids), encoding="utf-8")
    grids_file.write_text(json.dumps(grids), encoding="utf-8")

    usable = sum(grids.get(n) is not None for n in names)
    print(f"\n{len(names)} photos in the {subset} subset, {usable} with a usable grid")
    if todo:
        print("this run:", dict(stats))
    print({s: len(ns) for s, ns in split_names.items()}, f"-> {root}")
