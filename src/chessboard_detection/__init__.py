"""Web demo: choose a photo of a chessboard and see the position it shows.

position.py   photo -> FEN, the detected grid, the lettered top-down board and a
              board diagram (uses the `enc_pv_project` pipeline)
server.py     local web server and the command `chessboard-demo`
page.html     the single page
model.pt      the trained square classifier selected in the report (3 MB)
"""

from chessboard_detection.server import main

__all__ = ["main"]
