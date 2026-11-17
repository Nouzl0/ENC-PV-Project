"""Command-line interface: `enc-pv-project train` and `enc-pv-project sweep`.

PyTorch is imported inside the commands so that `--help` stays fast.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer

app = typer.Typer(no_args_is_help=True, help="Chess piece recognition pipeline.")

# Options shared by `train` and `sweep`.
DataOpt = Annotated[
    Path, typer.Option(help="Folder with the photos + annotations.json")
]
ModelOpt = Annotated[str, typer.Option(help="cnn (default) or resnet18")]
EpochsOpt = Annotated[int, typer.Option(help="training epochs")]
SizeOpt = Annotated[int, typer.Option(help="crops are resized to size x size")]
RotOpt = Annotated[
    int,
    typer.Option(help="90 deg turns from standard view (a8 top-left) to grid order"),
]
RunsOpt = Annotated[Path, typer.Option(help="output folder")]

DEFAULT_DATA = Path("data/project")
DEFAULT_RUNS = Path("runs")


@app.command()
def train(
    data: DataOpt = DEFAULT_DATA,
    scale: Annotated[float, typer.Option(help="crop side / square side")] = 1.2,
    model: ModelOpt = "cnn",
    epochs: EpochsOpt = 30,
    seed: int = 0,
    size: SizeOpt = 64,
    rotations: RotOpt = 2,
    runs: RunsOpt = DEFAULT_RUNS,
) -> None:
    """Train one classifier at one crop scale (70/30 train/validation by image)."""
    from enc_pv_project.dataset import DatasetConfig
    from enc_pv_project.plots import plot_confusion, plot_curves
    from enc_pv_project.train import train as run_training

    config = DatasetConfig(data, rotations=rotations)
    res = run_training(config, model, scale, epochs, seed, size, out_dir=runs)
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
    data: DataOpt = DEFAULT_DATA,
    model: ModelOpt = "cnn",
    epochs: EpochsOpt = 30,
    size: SizeOpt = 64,
    rotations: RotOpt = 2,
    runs: RunsOpt = DEFAULT_RUNS,
) -> None:
    """Train once per scale (and seed) with everything else fixed, then compare."""
    from enc_pv_project.dataset import DatasetConfig
    from enc_pv_project.plots import plot_sweep
    from enc_pv_project.train import train as run_training

    config = DatasetConfig(data, rotations=rotations)
    rows = []
    for scale in scales:
        for seed in range(seeds):
            res = run_training(config, model, scale, epochs, seed, size, out_dir=runs)
            rows.append(
                {k: res[k] for k in ("scale", "seed", "val_acc", "val_piece_acc")}
            )

    print("\nscale   piece acc          all-squares acc")
    for scale in scales:
        piece = [r["val_piece_acc"] for r in rows if r["scale"] == scale]
        overall = [r["val_acc"] for r in rows if r["scale"] == scale]
        print(
            f"{scale:<7g} {np.mean(piece):.3f} +/- {np.std(piece):.3f}    "
            f"{np.mean(overall):.3f} +/- {np.std(overall):.3f}"
        )
    plot_path = runs / f"sweep_{model}.png"
    plot_sweep(rows, plot_path)
    print(f"plot: {plot_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
