"""Generate FEN annotations for the custom "snake" training dataset.

The 12 pieces form a chain that marches along a snake path over the board:
A8 -> H8, H7 -> A7, A6 -> H6, ... ending on A1. Image n (1-based) has the chain
head at path index n-1; piece i of the chain sits at index (n-1-i) if that is
on the board (0..63). Image 1 = only b-pawn on A8, image 75 = only w-king on A1.
"""

import json
from pathlib import Path

import chess

# chain order, head first, as FEN letters (lowercase = black, uppercase = white)
CHAIN = ["p", "r", "n", "b", "q", "k", "P", "R", "N", "B", "Q", "K"]
N_SQUARES = 64
N_IMAGES = N_SQUARES + len(CHAIN) - 1  # 75


def snake_square(idx: int) -> chess.Square:
    """Path index -> square (A8 -> H8, H7 -> A7, ...)."""
    row, pos = divmod(idx, 8)
    file = pos if row % 2 == 0 else 7 - pos
    return chess.square(file, 7 - row)


def fen_for(image_no: int) -> str:
    head = image_no - 1
    board = chess.Board(None)
    for i, piece in enumerate(CHAIN):
        idx = head - i
        if 0 <= idx < N_SQUARES:
            board.set_piece_at(snake_square(idx), chess.Piece.from_symbol(piece))
    return board.board_fen()


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "data" / "project" / "annotations.json"
    data = {f"{n}.jpeg": fen_for(n) for n in range(1, N_IMAGES + 1)}
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(data)} annotations to {out}")


if __name__ == "__main__":
    main()
