"""The 13 square classes: empty + 6 piece types x 2 colours."""

from __future__ import annotations

import chess

CLASS_NAMES = [
    "empty",
    "b_pawn", "b_rook", "b_knight", "b_bishop", "b_queen", "b_king",
    "w_pawn", "w_rook", "w_knight", "w_bishop", "w_queen", "w_king",
]  # fmt: skip
EMPTY = 0
NUM_CLASSES = len(CLASS_NAMES)

_TYPE_ORDER = [
    chess.PAWN, chess.ROOK, chess.KNIGHT, chess.BISHOP, chess.QUEEN, chess.KING,
]  # fmt: skip


def piece_class(piece: chess.Piece) -> int:
    """python-chess Piece -> class index (black 1..6, white 7..12)."""
    colour_offset = 0 if piece.color == chess.BLACK else 6
    return 1 + _TYPE_ORDER.index(piece.piece_type) + colour_offset
