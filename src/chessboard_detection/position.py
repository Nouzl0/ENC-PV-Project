"""Photo -> chess position and the three pictures the demo page shows."""

from __future__ import annotations

import base64

import chess
import chess.svg
import cv2
import numpy as np

from enc_pv_project.board import detect_board, warp_board
from enc_pv_project.predict import Classifier, classify_squares

MAX_SIDE = 1600  # larger photos are scaled down first

GRID_COLOUR = (0, 255, 0)  # BGR
WHITE_PIECE = (0, 0, 230)  # red letters
BLACK_PIECE = (230, 90, 0)  # blue letters


def read_position(img: np.ndarray, clf: Classifier) -> dict | None:
    """Read the position in a BGR photo, or None if no board is found.

    Returns the FEN piece placement and three pictures as data URLs: the photo with
    the detected grid, the top-down board with the recognised pieces lettered, and a
    board diagram.
    """
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    det = detect_board(img)
    if det is None:
        return None
    position = classify_squares(img, det.grid, clf)

    photo = img.copy()
    cv2.polylines(photo, [det.grid.astype(np.int32)], True, GRID_COLOUR, 4)
    # top-down view turned like the position: a8 at the upper left
    board = np.ascontiguousarray(
        np.rot90(warp_board(img, det.grid), position.rotations)
    )
    draw_pieces(board, position.board)
    diagram = chess.svg.board(position.board).encode()
    return {
        "fen": position.board.board_fen(),
        "photo": _jpeg(photo),
        "board": _jpeg(board),
        "diagram": "data:image/svg+xml;base64," + base64.b64encode(diagram).decode(),
    }


def draw_pieces(board: np.ndarray, position: chess.Board) -> None:
    """Draw the grid and the letter of each recognised piece on a top-down board."""
    cell = board.shape[0] / 8
    for i in range(1, 8):
        p = round(i * cell)
        cv2.line(board, (p, 0), (p, board.shape[0]), GRID_COLOUR, 1)
        cv2.line(board, (0, p), (board.shape[0], p), GRID_COLOUR, 1)
    for i, square in enumerate(chess.SQUARES_180):  # a8, b8, ..., h1
        piece = position.piece_at(square)
        if piece is not None:
            colour = WHITE_PIECE if piece.color == chess.WHITE else BLACK_PIECE
            x, y = int((i % 8 + 0.3) * cell), int((i // 8 + 0.7) * cell)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(board, piece.symbol().upper(), (x, y), font, 2, colour, 4)


def _jpeg(img: np.ndarray) -> str:
    """BGR image -> JPEG data URL."""
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
