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

from enc_pv_project.classes import NUM_CLASSES, accuracies
from enc_pv_project.dataset import DatasetConfig, SquareDataset, split_names
from enc_pv_project.model import build_model, init_from, pick_device

RESULT_FIELDS = [
    "time", "model", "scale", "seed", "epochs", "size",
    "train_images", "val_images", "val_acc", "val_piece_acc", "best_epoch",
    "dataset", "init", "augment", "lr",
]  # fmt: skip


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _crops(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch holds whole photos, (photos, 64, ...); flatten it to single crops."""
    return x.flatten(0, 1), y.flatten()


def _append_result(results: Path, row: dict) -> None:
    """Append a row to results.csv; an older file without the newer columns is
    rewritten once with them (left empty for the old rows)."""
    rows = []
    if results.exists():
        with results.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != RESULT_FIELDS:
                rows = list(reader)
    mode = "w" if rows or not results.exists() else "a"
    with results.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, RESULT_FIELDS, restval="")
        if mode == "w":
            writer.writeheader()
        writer.writerows([*rows, row])


def _class_weights(labels: np.ndarray) -> torch.Tensor:
    """Inverse-sqrt class frequency (empty squares are ~70% of the ChessReD crops)."""
    counts = np.bincount(labels, minlength=NUM_CLASSES).clip(min=1)
    w = 1.0 / np.sqrt(counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Accuracy over all squares, over piece squares only, and the confusion matrix."""
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)  # rows = truth, cols = pred
    for x, y in loader:
        x, y = _crops(x, y)
        pred = model(x.to(device)).argmax(1).cpu().numpy()
        np.add.at(cm, (y.numpy(), pred), 1)
    acc, piece_acc = accuracies(cm)
    return {"acc": acc, "piece_acc": piece_acc, "confusion": cm}


def train(
    config: DatasetConfig,
    model_name: str = "cnn",
    scale: float = 1.2,
    epochs: int = 30,
    seed: int = 0,
    size: int = 64,
    batch_images: int = 4,
    lr: float = 2e-3,
    out_dir: Path = Path("runs"),
    init: Path | None = None,
    augment: str = "basic",
) -> dict:
    """Train one model at one crop scale; returns the best validation metrics.

    The best epoch is chosen by piece-square accuracy (plain accuracy is dominated by
    empty squares). Writes `runs/<dataset>_<model>_s<scale>_seed<seed>.pt` and appends a
    row to `runs/results.csv`. Each batch holds `batch_images` photos (64 crops each).
    `augment` is the training augmentation level ("basic" or "full", see `augment.py`);
    "full" adds `_augfull` to the run's file names. `init` starts from the weights of
    an earlier checkpoint (fine-tuning); the names then end in `_ft`.
    """
    _seed_everything(seed)
    device = pick_device()
    train_names, val_names = split_names(config)
    train_ds = SquareDataset(config, train_names, scale, size, augment=augment)
    val_ds = SquareDataset(config, val_names, scale, size)
    print(
        f"{model_name} scale={scale} seed={seed} augment={augment} lr={lr:g} "
        f"device={device} | "
        f"{len(train_ds)} train / {len(val_ds)} val images, "
        f"{len(train_ds.labels)} / {len(val_ds.labels)} crops"
    )

    train_dl = DataLoader(train_ds, batch_images, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_images)

    model = build_model(model_name)
    if init is not None:
        init_from(model, model_name, init)
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=_class_weights(train_ds.labels).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_dl)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{config.image_dir.name}_{model_name}_s{scale:g}_seed{seed}"
    if augment != "basic":
        tag += f"_aug{augment}"
    if init is not None:
        tag += "_ft"
    best = {"piece_acc": -1.0, "acc": 0.0, "epoch": 0}
    history = {"loss": [], "val_acc": [], "val_piece_acc": []}

    progress = tqdm(range(1, epochs + 1), desc=tag, unit="epoch")
    for epoch in progress:
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = _crops(x, y)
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
                    "augment": augment,
                    "lr": lr,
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
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "val_acc": round(best["acc"], 4),
        "val_piece_acc": round(best["piece_acc"], 4),
        "best_epoch": best["epoch"],
        "dataset": config.image_dir.name,
        "init": init.name if init is not None else "",
        "augment": augment,
        "lr": lr,
    }
    _append_result(out_dir / "results.csv", row)
    return {**row, "confusion": best["confusion"], "history": history, "tag": tag}
