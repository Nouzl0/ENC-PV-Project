# Project Assignment

**Project title:** Recognition of Chess Pieces and Their Positions
**Course:** ENC-PV - (Computer Vision)
**Institution:** Mendel University in Brno, Faculty of Business and Economics
**Author:** Dominik Farlík, Nikolas Nosál

## Goal

The goal of the project is to design and implement a computer vision system that automatically determines the **current classification and arrangement of chess pieces** from a photograph of a chessboard. The output is the position written in **FEN** (Forsyth–Edwards Notation).

## Data
Photographs of real chessboards with pieces made by us or from the public dataset like [end-to-end-chess-recognition](https://github.com/tmasouris/end-to-end-chess-recognition).
With our own pictures.

## Proposed Approach

```text
photo → board detection → perspective correction → 64 squares → classification → FEN
```

1. **Board detection** – locate the 8×8 playing area in the photo (edges, Hough transform, corner estimation).
2. **Perspective correction** – warp the board to a top-down view.
3. **Square segmentation** – split the board into 64 squares and crop each one.
4. **Square classification** – decide whether each square is empty and, if not, which piece (type and colour) stands on it: 13 classes in total (6 types × 2 colours + empty).
5. **Position assembly** – combine the results into a FEN string.

### Tools
- Implemented in **Python** (≥ 3.14) using **OpenCV** (board detection), **PyTorch** (square classifier) and **python-chess** (FEN), with a CLI built on **Typer**.
- Dependencies managed with **uv**.
- Documentation written in **MyST Markdown** (`mystmd`), exportable to web and PDF.

## Schedule

| Phase | Content | Status |
| ----- | ------- | ------ |
| 1 | Project setup, documentation, data preparation | done |
| 2 | Board detection and square grid | done |
| 3 | Square cropping and training data preparation | done |
| 4 | Piece classification | done |
| 5 | FEN assembly, CLI, evaluation | done |
| 6 | Finalising the project report | done |
| 7 | Demo of the board detector (`chessboard-demo`) | done |