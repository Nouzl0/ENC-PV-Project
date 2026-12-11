"""Demo: a local web page that reads a chess position from a photo.

uv run chessboard-demo [--checkpoint runs/tmasouris_cnn_s1.2_seed0.pt] [--port 8000]
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import chess
import chess.svg
import cv2
import numpy as np

from enc_pv_project.board import detect_board, warp_board
from enc_pv_project.predict import Classifier, classify_squares, load_classifier

MAX_SIDE = 1600  # larger photos are scaled down first

PAGE = b"""<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<title>Chess position from a photo</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 1100px; margin: 2em auto; }
  div { display: flex; gap: 1em; }
  img { width: 33%; }
</style>
<h1>Chess position from a photo</h1>
<input type="file" accept="image/*" id="file">
<p id="status"></p>
<p><code id="fen"></code></p>
<div><img id="photo"><img id="board"><img id="diagram"></div>
<script>
  file.onchange = async () => {
    status.textContent = "...";
    const response = await fetch("/", { method: "POST", body: file.files[0] });
    const answer = await response.json();
    status.textContent = answer.error || "";
    fen.textContent = answer.fen || "";
    for (const id of ["photo", "board", "diagram"]) {
      document.getElementById(id).src = answer[id] || "";
    }
  };
</script>
"""


def read_position(img: np.ndarray, clf: Classifier) -> dict | None:
    """Photo -> FEN and three pictures (data URLs), or None if no board is found."""
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    det = detect_board(img)
    if det is None:
        return None
    position = classify_squares(img, det.grid, clf)

    photo = img.copy()
    cv2.polylines(photo, [det.grid.astype(np.int32)], True, (0, 255, 0), 4)
    # top-down view turned like the position: a8 at the upper left
    board = np.ascontiguousarray(
        np.rot90(warp_board(img, det.grid), position.rotations)
    )
    _draw_pieces(board, position.board)
    return {
        "fen": position.board.board_fen(),
        "photo": _jpeg(photo),
        "board": _jpeg(board),
        "diagram": "data:image/svg+xml;base64,"
        + base64.b64encode(chess.svg.board(position.board).encode()).decode(),
    }


def _draw_pieces(board: np.ndarray, position: chess.Board) -> None:
    """Grid lines and the letter of each recognised piece (white red, black blue)."""
    cell = board.shape[0] / 8
    for i in range(1, 8):
        p = round(i * cell)
        cv2.line(board, (p, 0), (p, board.shape[0]), (0, 255, 0), 1)
        cv2.line(board, (0, p), (board.shape[0], p), (0, 255, 0), 1)
    for i, square in enumerate(chess.SQUARES_180):  # a8, b8, ..., h1
        piece = position.piece_at(square)
        if piece is not None:
            colour = (0, 0, 230) if piece.color == chess.WHITE else (230, 90, 0)
            x, y = int((i % 8 + 0.3) * cell), int((i // 8 + 0.7) * cell)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(board, piece.symbol().upper(), (x, y), font, 2, colour, 4)


def _jpeg(img: np.ndarray) -> str:
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


class Handler(BaseHTTPRequestHandler):
    clf: Classifier  # set by `main`

    def do_GET(self) -> None:
        self._send(PAGE, "text/html")

    def do_POST(self) -> None:
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            answer = {"error": "Not an image."}
        else:
            answer = read_position(img, self.clf) or {"error": "No board found."}
        self._send(json.dumps(answer).encode(), "application/json")

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(prog="chessboard-demo", description=__doc__)
    ap.add_argument(
        "--checkpoint", type=Path, default=Path("runs/tmasouris_cnn_s1.2_seed0.pt")
    )
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    Handler.clf = load_classifier(args.checkpoint)
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"demo on {url}  (Ctrl+C to stop)", flush=True)
    webbrowser.open(url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
