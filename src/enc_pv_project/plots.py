"""matplotlib plots for training runs; every function saves a PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np

from enc_pv_project.classes import CLASS_NAMES


def plot_curves(history: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(history["loss"])
    ax[0].set(title="Training loss", xlabel="epoch")
    ax[1].plot(history["val_acc"], label="all squares")
    ax[1].plot(history["val_piece_acc"], label="piece squares")
    ax[1].set(title="Validation accuracy", xlabel="epoch", ylim=(0, 1.02))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    n = len(CLASS_NAMES)
    ax.set(xticks=range(n), yticks=range(n), xlabel="predicted", ylabel="true")
    ax.set_xticklabels(CLASS_NAMES, rotation=70, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(
                    j, i, cm[i, j], ha="center", va="center", color=color, fontsize=7
                )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sweep(rows: list[dict], path: Path) -> None:
    """Validation piece-square accuracy against crop scale, one line per augmentation
    level (mean over seeds, dots = single runs)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for level in sorted({r["augment"] for r in rows}):
        sub = [r for r in rows if r["augment"] == level]
        scales = sorted({r["scale"] for r in sub})
        by_scale = [
            [r["val_piece_acc"] for r in sub if r["scale"] == s] for s in scales
        ]
        (line,) = ax.plot(
            scales, [np.mean(v) for v in by_scale], marker="o", label=f"{level} aug."
        )
        for s, values in zip(scales, by_scale, strict=True):
            ax.scatter([s] * len(values), values, alpha=0.35, color=line.get_color())
    ax.set(
        xlabel="crop scale (crop side / square side)",
        ylabel="validation piece-square accuracy",
        title="Crop scale comparison",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
