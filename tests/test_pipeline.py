"""Unit tests for the parts of the pipeline that do not need training or photos.

Run with `uv run pytest`. The only data file used is data/project/annotations.json,
which is tracked in git.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import chess
import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from enc_pv_project.augment import geometric, photometric, window
from enc_pv_project.classes import (
    BLACK_CLASSES,
    NUM_CLASSES,
    WHITE_CLASSES,
    accuracies,
    board_to_grid,
    grid_to_board,
)
from enc_pv_project.dataset import (
    TEST_DIR,
    crops_to_tensor,
    default_test_split,
    get_config,
    labels_in_image_order,
    load_split,
    photo_rotations,
    split_annotations,
)
from enc_pv_project.main import app
from enc_pv_project.model import SmallCNN, build_model, init_from
from enc_pv_project.orientation import auto_rotations
from enc_pv_project.prepare import _orientation
from enc_pv_project.squares import MAX_SCALE, slice_squares, warp_padded
from enc_pv_project.train import RESULT_FIELDS, _append_result

ROOT = Path(__file__).resolve().parents[1]
FEN = "r3k3/1p6/8/8/4P3/8/6P1/R3K3"


# -- labels and boards ---------------------------------------------------------------


def test_board_grid_round_trip():
    board = chess.Board(None)
    board.set_board_fen(FEN)
    grid = board_to_grid(board)
    assert grid.shape == (8, 8)
    assert grid_to_board(grid).board_fen() == FEN


@pytest.mark.parametrize("k", range(4))
def test_labels_rotation_is_inverted_by_predict(k):
    # predict.py turns image-order labels back with np.rot90(labels, k).
    labels = labels_in_image_order(FEN, k)
    assert grid_to_board(np.rot90(labels, k)).board_fen() == FEN


def test_custom_photos_start_at_h1():
    # Custom photos: grid corner 0 is H1 (rotations=2), so a piece on h1 is at [0, 0].
    labels = labels_in_image_order("8/8/8/8/8/8/8/7K", 2)
    assert labels[0, 0] == WHITE_CLASSES[-1]
    assert labels.sum() == WHITE_CLASSES[-1]


def test_class_ranges_match_colours():
    for cls in BLACK_CLASSES:
        assert grid_to_board(np.full((8, 8), cls)).piece_at(0).color == chess.BLACK
    for cls in WHITE_CLASSES:
        assert grid_to_board(np.full((8, 8), cls)).piece_at(0).color == chess.WHITE


def test_accuracies():
    cm = np.eye(NUM_CLASSES, dtype=int)
    cm[1, 0] = 1  # one black pawn predicted as empty
    acc, piece_acc = accuracies(cm)
    assert acc == pytest.approx(13 / 14)
    assert piece_acc == pytest.approx(12 / 13)


# -- orientation ---------------------------------------------------------------------


def _synthetic_pieces(k: int, scale: float) -> list[dict]:
    """Piece boxes on a 800 px grid whose image order is the standard view turned k
    times; coordinates are divided by `scale` like ChessReD's full-size annotations."""
    image_order = np.rot90(np.arange(64).reshape(8, 8), -k)
    pieces = []
    for name in ("a8", "h8", "h1", "a1", "e4", "b7", "g2"):
        sq = chess.parse_square(name)
        standard = chess.SQUARES_180.index(sq)
        r, c = np.argwhere(image_order == standard)[0]
        x, y = (c * 100 + 45) / scale, (r * 100 + 41) / scale
        pieces.append(
            {"chessboard_position": name, "bbox": [x, y, 10 / scale, 10 / scale]}
        )
    return pieces


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("scale", [1.0, 1024 / 3024])
def test_prepare_orientation(k, scale):
    grid = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)
    pieces = _synthetic_pieces(k, scale)
    assert _orientation(grid, pieces, scale) == (k, 1.0)
    # After prepare's roll, corner 0 is a8: the grid needs no rotation any more.
    assert _orientation(np.roll(grid, -k, axis=0), pieces, scale)[0] == 0


@pytest.mark.parametrize("k", range(4))
def test_auto_rotations(k):
    side = 120
    tiles = np.zeros((8, 8, side, side, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            tiles[r, c] = 220 if (r + c) % 2 == 0 else 40  # a8 light, standard view
    standard = np.zeros((8, 8), int)
    standard[0, :] = BLACK_CLASSES[1]
    standard[1, :] = BLACK_CLASSES[0]
    standard[6, :] = WHITE_CLASSES[0]
    standard[7, :] = WHITE_CLASSES[1]
    found = auto_rotations(np.rot90(tiles, -k, axes=(0, 1)), np.rot90(standard, -k))
    assert found == k


# -- crops and preprocessing ---------------------------------------------------------


def test_warp_and_slice_shapes():
    img = np.random.default_rng(0).integers(0, 255, (600, 600, 3), np.uint8)
    grid = np.array([[50, 50], [550, 60], [540, 550], [60, 540]], np.float32)
    tiles = slice_squares(warp_padded(img, grid), 1.2)
    assert tiles.shape == (8, 8, 120, 120, 3)


@pytest.mark.parametrize("scale", [0.9, MAX_SCALE + 0.1])
def test_slice_rejects_bad_scale(scale):
    with pytest.raises(ValueError):
        slice_squares(np.zeros((900, 900, 3), np.uint8), scale)


@pytest.mark.parametrize("augment", [None, "basic", "full"])
def test_crops_to_tensor(augment):
    crops = np.random.default_rng(1).integers(0, 255, (64, 120, 120, 3), np.uint8)
    x = crops_to_tensor(crops, 64, augment)
    assert x.shape == (64, 3, 64, 64)
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()


@pytest.mark.parametrize("scale", [1.0, 1.2, 1.5, 1.8])
def test_geometric_crop_sizes(scale):
    big_scale, side, margin = window(scale)
    tiles = slice_squares(np.zeros((900, 900, 3), np.uint8), big_scale)
    tiles = tiles.reshape(64, *tiles.shape[2:])
    basic = geometric(tiles, side, margin, "basic")
    full = geometric(tiles, side, margin, "full")
    assert {c.shape for c in basic} == {(side, side, 3)}
    assert all(c.shape[0] == c.shape[1] for c in full)
    assert len({c.shape[0] for c in full}) > 1  # zoom varies the crop side
    assert all(0.9 * side - 1 <= c.shape[0] <= 1.1 * side + 1 for c in full)


def test_colour_augmentation_keeps_light_and_dark_apart():
    """The per-photo colour change must not let a white piece become darker than a
    black one: that difference is what separates the two sides."""
    x = np.empty((2, 8, 8, 3), np.float32)
    x[0], x[1] = 0.85, 0.2  # light and dark crop of one photograph
    for _ in range(200):
        y = photometric(x.copy(), "full").mean(axis=(1, 2, 3))
        # per-crop gain/offset can move each crop, but not reverse a 0.65 gap
        assert y[0] > y[1]


def test_unknown_augmentation_is_rejected():
    with pytest.raises(ValueError):
        photometric(np.zeros((1, 8, 8, 3), np.float32), "strong")


# -- datasets ------------------------------------------------------------------------


def test_custom_split_is_by_photo_and_complete():
    config = get_config("custom", ROOT / "data" / "project")
    train, val = load_split(config, "train"), load_split(config, "val")
    assert not set(train) & set(val)
    assert len(train) + len(val) == 75
    assert len(val) == round(75 * config.val_fraction)
    with pytest.raises(ValueError):
        load_split(config, "holdout")


def test_custom_test_photos_are_held_out_and_valid():
    config = get_config("custom", ROOT / "data" / "project")
    assert default_test_split(config) == "test"
    test = split_annotations(config, "test")
    assert len(test) == 15
    assert all(name.startswith(f"{TEST_DIR}/") for name in test)
    assert not set(test) & set(load_split(config, "train") + load_split(config, "val"))
    for fen in test.values():
        board = chess.Board(None)
        board.set_board_fen(fen)
        assert len(board.pieces(chess.KING, chess.WHITE)) == 1
        assert len(board.pieces(chess.KING, chess.BLACK)) == 1
    rotations = photo_rotations(config, "test")
    assert set(rotations) == set(test)
    assert set(rotations.values()) <= {0, 1, 2, 3}
    assert photo_rotations(config, "val") == {}


def test_custom_without_test_photos_falls_back_to_val(tmp_path):
    (tmp_path / "annotations.json").write_text('{"1.jpeg": "8/8/8/8/8/8/8/8"}')
    config = get_config("custom", tmp_path)
    assert default_test_split(config) == "val"
    with pytest.raises(ValueError):
        load_split(config, "test")


def test_snake_annotations_match_file():
    path = ROOT / "scripts" / "make_annotations.py"
    spec = importlib.util.spec_from_file_location("make_annotations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.fen_for(1) == "p7/8/8/8/8/8/8/8"
    assert module.fen_for(2) == "rp6/8/8/8/8/8/8/8"
    assert module.fen_for(75) == "8/8/8/8/8/8/8/K7"
    config = get_config("custom", ROOT / "data" / "project")
    saved = __import__("json").loads(config.annotations.read_text("utf-8"))
    assert all(saved[f"{n}.jpeg"] == module.fen_for(n) for n in range(1, 76))


# -- models and results --------------------------------------------------------------


def test_small_cnn_forward():
    out = build_model("cnn")(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, NUM_CLASSES)


def test_init_from(tmp_path):
    source = SmallCNN()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": "cnn", "state_dict": source.state_dict()}, path)
    target = SmallCNN()
    init_from(target, "cnn", path)
    for a, b in zip(
        source.state_dict().values(), target.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        init_from(SmallCNN(), "resnet18", path)


def test_results_csv_migrates_old_header(tmp_path):
    results = tmp_path / "results.csv"
    old_fields = RESULT_FIELDS[: RESULT_FIELDS.index("dataset")]  # the first header
    with results.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, old_fields)
        writer.writeheader()
        writer.writerow({k: "old" for k in old_fields})
    _append_result(results, {k: "new" for k in RESULT_FIELDS})
    _append_result(results, {k: "newer" for k in RESULT_FIELDS})
    with results.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == RESULT_FIELDS
    assert [r["model"] for r in rows] == ["old", "new", "newer"]
    assert rows[0]["dataset"] == ""


# -- command line --------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        [],
        ["prepare-chessred"],
        ["train"],
        ["sweep"],
        ["predict"],
        ["test"],
        ["visualize"],
    ],
)
def test_cli_help(command):
    result = CliRunner().invoke(app, [*command, "--help"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", ["train", "sweep"])
def test_training_commands_have_experiment_options(command):
    result = CliRunner().invoke(app, [command, "--help"], terminal_width=200)
    for option in ("--augment", "--lr", "--scale", "--init"):
        assert option in result.output


def test_prepare_skips_photos_without_boxes(tmp_path):
    from collections import Counter

    from enc_pv_project.prepare import _prepare_photo

    stats = Counter()
    pieces = [{"chessboard_position": "a8", "category_id": 7}]  # no "bbox"
    assert _prepare_photo(tmp_path, "missing.jpg", pieces, 3024, stats) is None
    assert stats == {"no piece boxes": 1}
