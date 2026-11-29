"""The 13 square classes: empty + 6 piece types x 2 colours."""

from __future__ import annotations

import chess
import numpy as np

CLASS_NAMES = [
    "empty",
    "b_pawn", "b_rook", "b_knight", "b_bishop", "b_queen", "b_king",
    "w_pawn", "w_rook", "w_knight", "w_bishop", "w_queen", "w_king",
]  # fmt: skip
EMPTY = 0
NUM_CLASSES = len(CLASS_NAMES)
BLACK_CLASSES = range(1, 7)
WHITE_CLASSES = range(7, 13)

_TYPE_ORDER = [
    chess.PAWN, chess.ROOK, chess.KNIGHT, chess.BISHOP, chess.QUEEN, chess.KING,
]  # fmt: skip


def piece_class(piece: chess.Piece) -> int:
    """python-chess Piece -> class index (black 1..6, white 7..12)."""
    colour_offset = 0 if piece.color == chess.BLACK else 6
    return 1 + _TYPE_ORDER.index(piece.piece_type) + colour_offset


def class_to_piece(index: int) -> chess.Piece:
    """Class index 1..12 -> python-chess Piece (inverse of `piece_class`)."""
    colour = chess.BLACK if index in BLACK_CLASSES else chess.WHITE
    return chess.Piece(_TYPE_ORDER[(index - 1) % 6], colour)


# Grids are (8, 8) class indices in standard view: row 0 = rank 8, col 0 = file a,
# i.e. the square order of `chess.SQUARES_180` (a8, b8, ..., h1).


def board_to_grid(board: chess.Board) -> np.ndarray:
    """python-chess Board -> (8, 8) class grid in standard view."""
    pieces = map(board.piece_at, chess.SQUARES_180)
    return np.array([piece_class(p) if p else EMPTY for p in pieces]).reshape(8, 8)


def grid_to_board(grid: np.ndarray) -> chess.Board:
    """(8, 8) class grid in standard view -> python-chess Board."""
    board = chess.Board(None)
    for square, cls in zip(chess.SQUARES_180, grid.ravel(), strict=True):
        if cls != EMPTY:
            board.set_piece_at(square, class_to_piece(int(cls)))
    return board


def accuracies(cm: np.ndarray) -> tuple[float, float]:
    """(all-squares, piece-squares) accuracy of a confusion matrix (rows = truth)."""
    pieces = cm[EMPTY + 1 :]
    return (
        float(np.trace(cm) / max(cm.sum(), 1)),
        float(np.trace(pieces[:, EMPTY + 1 :]) / max(pieces.sum(), 1)),
    )
