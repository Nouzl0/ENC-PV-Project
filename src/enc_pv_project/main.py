"""Command-line interface of `enc-pv-project`.

    prepare-chessred   convert the ChessReD dataset to photo -> FEN
    train / sweep      train the square classifier (one crop scale / several)
    predict            photo -> FEN
    test               whole-pipeline accuracy on photos with known positions
    visualize          debug images of board detection, rectification and crops

Every command works on one of two datasets, chosen with `--dataset`.
PyTorch is imported inside the commands so that `--help` stays fast.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from statistics import mean, pstdev
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, help="Chess piece recognition pipeline.")


class Dataset(StrEnum):
    custom = "custom"  # data/project, the snake photos
    chessred = "chessred"  # data/tmasouris


class Augment(StrEnum):
    basic = "basic"  # shift, quarter turn, brightness/contrast
    full = "full"  # basic + flip, zoom, blur, noise, colour (see augment.py)


class Subset(StrEnum):
    two_k = "2k"  # ChessReD2K, the dataset's ~2k photo subset
    full = "full"  # all 10.8k photos; only the 2k subset has piece boxes


# Options shared by several commands.
DatasetOpt = Annotated[Dataset, typer.Option(help="which dataset to use")]
DataOpt = Annotated[
    Path | None, typer.Option(help="override the dataset's photo folder")
]
ModelOpt = Annotated[str, typer.Option(help="cnn (default) or resnet18")]
EpochsOpt = Annotated[int, typer.Option(help="training epochs")]
SizeOpt = Annotated[int, typer.Option(help="crops are resized to size x size")]
BatchOpt = Annotated[int, typer.Option(help="photos per batch (64 crops each)")]
RotOpt = Annotated[
    int | None,
    typer.Option(
        help="90 deg turns from standard view (a8 top-left) to grid order; "
        "default: the dataset's (custom: 2, chessred: detected automatically)"
    ),
]
RunsOpt = Annotated[Path, typer.Option(help="output folder")]
CheckpointOpt = Annotated[Path, typer.Option(help="trained model (runs/*.pt)")]
InitOpt = Annotated[
    Path | None,
    typer.Option(help="start from this checkpoint's weights (fine-tuning)"),
]
ScaleOpt = Annotated[float, typer.Option(help="crop side / square side")]
LrOpt = Annotated[float, typer.Option(help="peak learning rate (fine-tuning: 5e-4)")]

DEFAULT_RUNS = Path("runs")


@app.command("prepare-chessred")
def prepare_chessred(
    data: Annotated[Path, typer.Option(help="ChessReD folder")] = Path(
        "data/tmasouris"
    ),
    subset: Annotated[
        Subset,
        typer.Option(
            help="2k, or full: FENs and splits for all 10.8k photos (for `test`), "
            "grids only for the 2k photos, the only ones with piece boxes"
        ),
    ] = Subset.two_k,
) -> None:
    """Convert ChessReD to photo -> FEN (fens.json, splits.json, grids.json, boards/).

    Detects the board in every photo (about 1 s each, resumable) and works out its
    orientation from the annotated piece positions.
    """
    from enc_pv_project.prepare import prepare_chessred as run

    run(data, subset.value)


@app.command()
def train(
    dataset: DatasetOpt = Dataset.custom,
    data: DataOpt = None,
    scale: ScaleOpt = 1.2,
    model: ModelOpt = "cnn",
    epochs: EpochsOpt = 30,
    seed: int = 0,
    size: SizeOpt = 64,
    batch_images: BatchOpt = 4,
    augment: Annotated[
        Augment, typer.Option(help="training augmentation level")
    ] = Augment.basic,
    lr: LrOpt = 2e-3,
    rotations: RotOpt = None,
    init: InitOpt = None,
    runs: RunsOpt = DEFAULT_RUNS,
) -> None:
    """Train one classifier at one crop scale (train/validation split by photo)."""
    from enc_pv_project.dataset import get_config
    from enc_pv_project.plots import plot_confusion, plot_curves
    from enc_pv_project.train import train as run_training

    config = get_config(dataset.value, data, rotations)
    res = run_training(
        config,
        model,
        scale,
        epochs,
        seed,
        size,
        batch_images,
        lr=lr,
        out_dir=runs,
        init=init,
        augment=augment.value,
    )
    plot_curves(res["history"], runs / f"{res['tag']}_curves.png")
    plot_confusion(res["confusion"], runs / f"{res['tag']}_confusion.png")
    print(
        f"best epoch {res['best_epoch']}: val acc {res['val_acc']:.3f}, "
        f"piece acc {res['val_piece_acc']:.3f}  -> {runs}"
    )


@app.command()
def sweep(
    scales: Annotated[
        list[float], typer.Option(help="repeat the option: --scales 1.0 --scales 1.4")
    ] = [1.0, 1.2, 1.4, 1.6],  # noqa: B006 (typer copies list defaults)
    seeds: Annotated[int, typer.Option(help="runs per scale (seeds 0..n-1)")] = 1,
    dataset: DatasetOpt = Dataset.custom,
    data: DataOpt = None,
    model: ModelOpt = "cnn",
    epochs: EpochsOpt = 30,
    size: SizeOpt = 64,
    batch_images: BatchOpt = 4,
    augment: Annotated[
        list[Augment],
        typer.Option(help="repeat to compare levels: --augment basic --augment full"),
    ] = [Augment.basic],  # noqa: B006
    lr: LrOpt = 2e-3,
    rotations: RotOpt = None,
    init: InitOpt = None,
    runs: RunsOpt = DEFAULT_RUNS,
) -> None:
    """Train once per augmentation level x scale x seed, then compare on validation."""
    from enc_pv_project.dataset import get_config
    from enc_pv_project.plots import plot_sweep
    from enc_pv_project.train import train as run_training

    config = get_config(dataset.value, data, rotations)
    rows = [
        run_training(
            config,
            model,
            scale,
            epochs,
            seed,
            size,
            batch_images,
            lr=lr,
            out_dir=runs,
            init=init,
            augment=level.value,
        )
        for level in augment
        for scale in scales
        for seed in range(seeds)
    ]

    print("\naugment  scale   piece acc          all-squares acc")
    for level in augment:
        for scale in scales:
            runs_here = [
                r for r in rows if r["augment"] == level and r["scale"] == scale
            ]
            piece = [r["val_piece_acc"] for r in runs_here]
            overall = [r["val_acc"] for r in runs_here]
            print(
                f"{level:<8} {scale:<7g} {mean(piece):.3f} +/- {pstdev(piece):.3f}    "
                f"{mean(overall):.3f} +/- {pstdev(overall):.3f}"
            )
    suffix = "_ft" if init is not None else ""
    plot_path = runs / f"sweep_{config.image_dir.name}_{model}{suffix}.png"
    plot_sweep(rows, plot_path)
    print(f"plot: {plot_path}")


@app.command()
def predict(
    photo: Annotated[Path, typer.Argument(help="photo of a chessboard")],
    checkpoint: CheckpointOpt,
    dataset: DatasetOpt = Dataset.custom,
    rotations: RotOpt = None,
    svg: Annotated[Path | None, typer.Option(help="also save the board as SVG")] = None,
) -> None:
    """Print the FEN piece placement predicted for one photo."""
    import chess.svg

    from enc_pv_project.dataset import get_config
    from enc_pv_project.predict import load_classifier, predict_photo

    rotation = get_config(dataset.value).inference_rotations(rotations)
    try:
        board = predict_photo(photo, load_classifier(checkpoint), rotation)
    except ValueError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(1) from err
    print(board.board_fen())
    if svg is not None:
        svg.write_text(chess.svg.board(board), encoding="utf-8")
        print(f"board image: {svg}")


@app.command()
def test(
    checkpoint: CheckpointOpt,
    dataset: DatasetOpt = Dataset.custom,
    data: DataOpt = None,
    split: Annotated[
        str | None,
        typer.Option(help="train, val or test; default: test (chessred), val (custom)"),
    ] = None,
    rotations: RotOpt = None,
    out: Annotated[Path, typer.Option(help="output folder")] = Path("runs/test"),
) -> None:
    """Test the whole pipeline (photo -> FEN) on photos with known positions."""
    from enc_pv_project.dataset import default_test_split, get_config
    from enc_pv_project.evaluate import evaluate

    config = get_config(dataset.value, data)
    split = split or default_test_split(config)
    rotation = config.inference_rotations(rotations)
    res = evaluate(config, checkpoint, rotation, out, split)
    print(
        f"\nimages:               {res['images']} ({res['no_board']} without a board)"
    )
    print(f"exact-board accuracy: {res['exact_board']:.3f}")
    print(f"square accuracy:      {res['square_acc']:.3f}")
    print(f"piece-square acc.:    {res['piece_acc']:.3f}")
    print(f"wrong squares/image:  {res['wrong_per_image']:.2f}")
    print(f"details in {out}")


@app.command()
def visualize(
    photos: Annotated[list[Path], typer.Argument(help="photos of chessboards")],
    scale: ScaleOpt = 1.2,
    augment: Annotated[
        Augment | None,
        typer.Option(help="also write the crops as one training step would see them"),
    ] = None,
    out: Annotated[Path, typer.Option(help="output folder")] = Path("runs/visualize"),
    show: Annotated[
        bool, typer.Option(help="also open windows (any key: next)")
    ] = False,
) -> None:
    """Debug images of board detection, rectification and the square crops."""
    import cv2

    from enc_pv_project.visualize import visualize_photo

    level = augment.value if augment is not None else None
    for photo in photos:
        try:
            images = visualize_photo(photo, out, scale, level)
        except ValueError as err:
            typer.echo(f"error: {err}", err=True)
            continue
        status = "board found" if "warp" in images else "NO BOARD FOUND"
        print(f"{photo.name}: {status} -> {out}")
        if show:
            for name, image in images.items():
                h, w = image.shape[:2]
                factor = min(1.0, 900 / max(h, w))
                cv2.imshow(name, cv2.resize(image, None, fx=factor, fy=factor))
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
