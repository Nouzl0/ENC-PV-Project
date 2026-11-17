"""Training and validation of the square classifier."""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from enc_pv_project.classes import EMPTY, NUM_CLASSES
from enc_pv_project.dataset import DatasetConfig, SquareDataset, split_names
from enc_pv_project.model import build_model, pick_device

RESULT_FIELDS = [
    "time", "model", "scale", "seed", "epochs", "size",
    "train_images", "val_images", "val_acc", "val_piece_acc", "best_epoch",
]  # fmt: skip


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _class_weights(labels: np.ndarray) -> torch.Tensor:
    """Inverse-sqrt class frequency (empty squares are ~84% of the crops)."""
    counts = np.bincount(labels, minlength=NUM_CLASSES).clip(min=1)
    w = 1.0 / np.sqrt(counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Accuracy over all squares, over piece squares only, and the confusion matrix."""
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)  # rows = truth, cols = pred
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu().numpy()
        np.add.at(cm, (y.numpy(), pred), 1)
    total = cm.sum()
    pieces = cm[EMPTY + 1 :].sum()
    return {
        "acc": float(np.trace(cm) / max(total, 1)),
        "piece_acc": float(np.trace(cm[EMPTY + 1 :, EMPTY + 1 :]) / max(pieces, 1)),
        "confusion": cm,
    }


def train(
    config: DatasetConfig,
    model_name: str = "cnn",
    scale: float = 1.2,
    epochs: int = 30,
    seed: int = 0,
    size: int = 64,
    batch_size: int = 64,
    lr: float = 2e-3,
    out_dir: Path = Path("runs"),
) -> dict:
    """Train one model at one crop scale; returns the best validation metrics.

    The best epoch is chosen by piece-square accuracy (plain accuracy is dominated by
    empty squares). Writes `runs/<model>_s<scale>_seed<seed>.pt` and appends a row to
    `runs/results.csv`.
    """
    _seed_everything(seed)
    device = pick_device()
    train_names, val_names = split_names(config)
    train_ds = SquareDataset(config, train_names, scale, size, augment=True)
    val_ds = SquareDataset(config, val_names, scale, size, augment=False)
    print(
        f"{model_name} scale={scale} seed={seed} device={device} | "
        f"{len(train_names)} train / {len(val_names)} val images, "
        f"{len(train_ds)} / {len(val_ds)} crops"
    )

    train_dl = DataLoader(train_ds, batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size)

    model = build_model(model_name).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=_class_weights(train_ds.labels).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_dl)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{model_name}_s{scale:g}_seed{seed}"
    best = {"piece_acc": -1.0, "acc": 0.0, "epoch": 0}
    history = {"loss": [], "val_acc": [], "val_piece_acc": []}

    progress = tqdm(range(1, epochs + 1), desc=tag, unit="epoch")
    for epoch in progress:
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        metrics = evaluate(model, val_dl, device)
        history["loss"].append(running / len(train_dl))
        history["val_acc"].append(metrics["acc"])
        history["val_piece_acc"].append(metrics["piece_acc"])
        progress.set_postfix(
            loss=f"{history['loss'][-1]:.4f}",
            acc=f"{metrics['acc']:.3f}",
            piece_acc=f"{metrics['piece_acc']:.3f}",
        )
        if metrics["piece_acc"] > best["piece_acc"]:
            best = {**metrics, "epoch": epoch}
            torch.save(
                {
                    "model": model_name,
                    "state_dict": model.state_dict(),
                    "scale": scale,
                    "size": size,
                },
                out_dir / f"{tag}.pt",
            )

    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "scale": scale,
        "seed": seed,
        "epochs": epochs,
        "size": size,
        "train_images": len(train_names),
        "val_images": len(val_names),
        "val_acc": round(best["acc"], 4),
        "val_piece_acc": round(best["piece_acc"], 4),
        "best_epoch": best["epoch"],
    }
    results = out_dir / "results.csv"
    new = not results.exists()
    with results.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, RESULT_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return {**row, "confusion": best["confusion"], "history": history, "tag": tag}
