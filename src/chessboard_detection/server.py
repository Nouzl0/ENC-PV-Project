"""Local web server of the demo and its command `chessboard-demo`.

    uv run chessboard-demo [--checkpoint CKPT] [--port 8000]

GET / serves `page.html`; POST / takes the bytes of a photo and answers with the JSON
of `position.read_position`, or {"error": ...}.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

from chessboard_detection.position import read_position
from enc_pv_project.predict import Classifier, load_classifier

HERE = Path(__file__).parent
PAGE = (HERE / "page.html").read_bytes()
# The model selected in the report (runs/tmasouris_cnn_s1.2_seed0.pt), shipped with
# the demo so that it runs without training.
DEFAULT_CHECKPOINT = HERE / "model.pt"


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
        pass  # keep the console quiet


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="chessboard-demo",
        description="Local web page that reads a chess position from a photo.",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="trained square classifier (default: the bundled model.pt)",
    )
    ap.add_argument("--port", type=int, default=8000, help="default: 8000")
    args = ap.parse_args()
    if not args.checkpoint.exists():
        ap.error(f"{args.checkpoint} not found")

    Handler.clf = load_classifier(args.checkpoint)
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"demo on {url}  (Ctrl+C to stop)", flush=True)
    webbrowser.open(url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
