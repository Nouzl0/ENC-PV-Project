"""Tests of the demo, with an untrained classifier (no data files, no browser)."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import HTTPServer

import cv2
import numpy as np
import pytest
import torch

from chessboard_detection import Handler, read_position
from enc_pv_project.model import build_model
from enc_pv_project.predict import Classifier

SIZE = 640
# where the corners of the 8 x 8 playing grid end up in the synthetic photo
GRID = np.array([[170, 150], [480, 165], [540, 470], [110, 460]], np.float32)


def synthetic_photo() -> np.ndarray:
    """A flat 8 x 8 board with a white border, seen in perspective on a grey table."""
    square, border = 60, 30
    side = 8 * square + 2 * border
    flat = np.full((side, side, 3), 235, np.uint8)
    for r in range(8):
        for c in range(8):
            if (r + c) % 2:
                y, x = border + r * square, border + c * square
                flat[y : y + square, x : x + square] = 40
    lo, hi = border, side - border
    inner = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], np.float32)
    h = cv2.getPerspectiveTransform(inner, GRID)
    return cv2.warpPerspective(flat, h, (SIZE, SIZE), borderValue=(120, 120, 120))


@pytest.fixture(scope="module")
def clf() -> Classifier:
    # untrained: the tests check the plumbing, not the accuracy
    torch.manual_seed(0)
    return Classifier(build_model("cnn").eval(), torch.device("cpu"), 1.2, 64)


def test_reads_a_position(clf):
    answer = read_position(synthetic_photo(), clf)
    assert len(answer["fen"].split("/")) == 8
    assert answer["photo"].startswith("data:image/jpeg;base64,")
    assert answer["board"].startswith("data:image/jpeg;base64,")
    assert answer["diagram"].startswith("data:image/svg+xml;base64,")


def test_no_board(clf):
    assert read_position(np.full((300, 400, 3), 128, np.uint8), clf) is None


def test_server(clf):
    Handler.clf = clf
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    try:
        assert b"<input" in urllib.request.urlopen(url).read()

        def post(data: bytes) -> dict:
            request = urllib.request.Request(url, data=data, method="POST")
            return json.loads(urllib.request.urlopen(request).read())

        photo = cv2.imencode(".png", synthetic_photo())[1].tobytes()
        assert "fen" in post(photo)
        assert post(b"not an image") == {"error": "Not an image."}
    finally:
        server.shutdown()
        server.server_close()
