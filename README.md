# Chess position recognition from a single photo

A system that reads a chess position from one ordinary photograph and writes it as a
FEN string. Classical image processing (OpenCV) finds the board and warps it to a
top-down view, and a small convolutional network (PyTorch) classifies each of the 64
squares. Seminar project for Computer Vision (ENC-PV), Mendel University in Brno; the
report is in [docs/](docs/).

![The demo: photo with the detected grid, top-down board with the recognised pieces, board diagram and FEN](assets/demo.png)

*The web demo on a ChessReD test photo: detected grid (green), top-down board with
the recognised pieces (white red, black blue), board diagram and FEN. Photo from the
ChessReD dataset (Masouris and van Gemert, 2024).*

## How it works

1. **Board detection**, without any learning. Canny edges and the Hough transform give
   straight segments; the board is the region where they are densest. A comb of nine
   evenly spaced lines, fitted to the edge profile, then finds the exact 8 x 8 grid
   inside the printed border.
2. **Top-down view.** A homography warps the board to a square image, and each square
   is cut out with a small margin (1.2 x the square), so that tall pieces stay inside.
3. **Square classifier.** A small CNN (0.8 million parameters) labels every crop as
   empty or one of 12 pieces.
4. **Orientation.** The colours of the squares show whether the board is turned
   sideways; the white pieces standing closer to rank 1 decide whether it is upside
   down. The result is the FEN piece placement.

On the full ChessReD test split (2,129 photos), the same test set as the end-to-end
network of Masouris and van Gemert:

| System | Boards without error | Squares wrong |
|---|--:|--:|
| Chesscog (modular) | 2.3 % | 73.6 % |
| ResNeXt (end-to-end) | 15.3 % | 5.3 % |
| **This project (modular)** | **38.0 %** | 5.7 % |

Most errors come from a few boards where the grid or the orientation is wrong; on the
other 93 % of the boards, 98.2 % of the squares are right. The report explains why.

## Repository

| Path | Content |
|---|---|
| [src/enc_pv_project/](src/enc_pv_project/) | the pipeline: board detection, crops, classifier, training, evaluation, CLI `enc-pv-project` |
| [src/chessboard_detection/](src/chessboard_detection/) | the web demo with the trained model, command `chessboard-demo` |
| [scripts/](scripts/) | custom-set annotations and the test on the full ChessReD test split |
| [tests/](tests/) | pytest suite; needs no training and no dataset |
| [docs/](docs/) | the report (MyST Markdown, exported to PDF with Typst) |
| [presentation/](presentation/) | 10 slides + 3 backup slides as `presentation.pptx`, built by `build.py` with python-pptx (`uv run --group presentation python presentation/build.py`); `figures.py` draws its pictures with the pipeline; `notes.md` holds the speaker notes |

### `enc_pv_project`: the pipeline

| Module | Role |
|---|---|
| `board.py` | board detection: Hough segments, board region, comb fit of the grid |
| `squares.py` | top-down warp and the 64 square crops at a chosen crop scale |
| `orientation.py` | turn of the board at inference: square colours, then piece ranks |
| `model.py` | the small CNN (and an optional ResNet18) |
| `dataset.py`, `augment.py` | square-crop datasets with cached warps; training augmentation |
| `train.py` | training and validation; checkpoints and `runs/results.csv` |
| `predict.py` | photo -> position with a trained classifier |
| `evaluate.py` | whole-system test on photos with known positions |
| `prepare.py` | conversion of ChessReD (COCO annotations) to photo -> FEN, with oriented grids |
| `classes.py` | the 13 square classes and conversions to and from python-chess boards |
| `visualize.py`, `plots.py` | debug images of every stage; training plots |
| `main.py` | the command-line interface |

### `chessboard_detection`: the demo

| File | Role |
|---|---|
| `position.py` | photo -> FEN and the three pictures shown (uses `enc_pv_project`) |
| `server.py` | local web server and the command `chessboard-demo` |
| `page.html` | the single page |
| `model.pt` | the trained classifier selected in the report (3 MB), so the demo runs without training |

## Installation

Needs Python 3.14 and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

PyTorch is installed from the Intel XPU index (Arc GPUs). On other machines change
the index URL in `pyproject.toml` to `https://download.pytorch.org/whl/cpu`;
everything runs on the CPU too. Behind a TLS-inspecting proxy add `--system-certs` to
`uv` commands.

## Running the demo

```
uv run chessboard-demo                     # opens http://localhost:8000
uv run chessboard-demo --port 8080 --checkpoint runs/<model>.pt
```

Choose a photo of a chessboard. The page shows the detected grid, the top-down board
with the recognised pieces, a board diagram and the FEN. The bundled model was trained
on ChessReD, which shows a single chess set, so it works best on photos of that set
(any ChessReD photo); other sets are recognised much worse (see the report).

## Reproducing the experiments

### Data

| Dataset | Folder | Content |
|---|---|---|
| custom | `data/project/` | 75 top-down photos `1.jpeg`..`75.jpeg` and `annotations.json` (photo -> FEN) |
| ChessReD | `data/tmasouris/` | the ChessReD photos `<game>/G###_IMG###.jpg` and its `annotations.json` (Masouris and van Gemert, 2024) |

Only `data/project/annotations.json` is in the repository. The custom labels are
generated by `uv run python scripts/make_annotations.py`: the pieces follow a fixed
movement, so each photo's number gives its position. ChessReD is converted once with
`prepare-chessred`, which writes `fens.json`, `splits.json`, `grids.json` and a cache
`boards/` next to the photos; delete the caches if the board detector changes.

### Commands

```
uv run enc-pv-project --help
```

| Command | What it does |
|---|---|
| `prepare-chessred [--subset 2k\|full]` | ChessReD -> photo/FEN table, official splits, detected and oriented grids. Only the 2,078 ChessReD2K photos have the piece boxes needed for orientation. |
| `train --dataset custom\|chessred [--scale --augment basic\|full --lr --epochs --init --seed]` | Train one classifier; writes `runs/<dataset>_<model>_s<scale>_seed<seed>[_augfull][_ft].pt`, curves, a confusion matrix and a row in `runs/results.csv`. `--init` fine-tunes from an earlier checkpoint. |
| `sweep --scales 1.0 --scales 1.2 ... [--augment basic --augment full] [--seeds N]` | One training run per augmentation level x crop scale x seed, with a comparison table and plot. |
| `predict PHOTO --checkpoint CKPT [--dataset] [--rotations] [--svg out.svg]` | Photo -> FEN. Orientation: fixed for custom, automatic for chessred. |
| `test --checkpoint CKPT [--dataset] [--split] [--out]` | Whole-system accuracy (detection, orientation, classification) on a held-out split. |
| `visualize PHOTO... [--scale] [--augment basic\|full] [--out] [--show]` | Debug images: Hough segments, board quad, grid, rectified board, the 64 crops. |

### Experiments of the report

Run from the project root, in this order (A is the expensive part, about two hours
per training run):

```
# A. ChessReD: augmentation at s = 1.2, crop-scale sweep with full augmentation
uv run enc-pv-project prepare-chessred --subset 2k
uv run enc-pv-project train --dataset chessred --scale 1.2 --augment basic
uv run enc-pv-project sweep --dataset chessred --scales 1.2 --scales 1.0 --scales 1.5 --scales 1.8 --augment full

# B. custom set from scratch: 4 scales x 2 levels x 3 seeds
uv run enc-pv-project sweep --dataset custom --scales 1.0 --scales 1.2 --scales 1.5 --scales 1.8 --augment basic --augment full --seeds 3

# C. custom set, fine-tuned from the ChessReD model
uv run enc-pv-project sweep --dataset custom --scales 1.2 --augment basic --augment full --seeds 3 --init runs/tmasouris_cnn_s1.2_seed0_augfull.pt --lr 5e-4 --epochs 15

# D. whole-system tests (inference only)
uv run enc-pv-project test --dataset custom --checkpoint runs/tmasouris_cnn_s1.2_seed0.pt --out runs/xdomain_basic
uv run enc-pv-project test --dataset custom --checkpoint runs/tmasouris_cnn_s1.2_seed0_augfull.pt --out runs/xdomain_full
uv run enc-pv-project test --dataset chessred --checkpoint runs/tmasouris_cnn_s1.2_seed0.pt --out runs/test_chessred
uv run enc-pv-project test --dataset custom --checkpoint runs/project_cnn_s1.2_seed0_augfull_ft.pt --out runs/test_custom_ft

# E. full ChessReD test split (2,129 photos), the test set of Masouris and van Gemert
uv run python scripts/test_full_chessred.py --checkpoint runs/tmasouris_cnn_s1.2_seed0.pt
uv run python scripts/test_scores.py   # class probabilities for precision, recall, F1, ROC
```

The model selected in the report is `runs/tmasouris_cnn_s1.2_seed0.pt` from step A;
the demo ships a copy of it as `src/chessboard_detection/model.pt`.

## Tests and code style

```
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests cover the label and board conversions, both orientation steps, the crop
geometry and preprocessing, the dataset splits, checkpoint loading and the CLI. They
need no training; the only data file they read is `data/project/annotations.json`.

## Report

The report's sources are in [docs/](docs/). Build the PDF (needs
[Typst](https://typst.app/)) with

```
cd docs
uv run myst build --pdf     # writes docs/exports/project.pdf; --html for the web version
```

## References

- A. Masouris and J. C. van Gemert. End-to-End Chess Recognition. VISAPP 2024. (ChessReD dataset, ResNeXt baseline)
- G. Wölflein and O. Arandjelović. Determining Chess Game State from an Image. Journal of Imaging, 2021. (Chesscog)
