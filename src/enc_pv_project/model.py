"""Square classifiers: a small CNN (default) and a fine-tuned ResNet18."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from enc_pv_project.classes import NUM_CLASSES


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """4 x (Conv3x3-BN-ReLU-MaxPool) -> 4x4 pool -> MLP (2048 -> 256 -> 128 -> 13).

    The 4x4 pool keeps coarse spatial layout (unlike a global pool) and makes the head
    independent of the input size.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _block(3, 32), _block(32, 64), _block(64, 128), _block(128, 128)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(name: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    if name == "cnn":
        return SmallCNN(num_classes)
    if name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.DEFAULT)  # downloads on first use
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"unknown model {name!r}, expected 'cnn' or 'resnet18'")


def init_from(model: nn.Module, model_name: str, checkpoint: Path) -> None:
    """Load the weights of a `train` checkpoint into `model` (for fine-tuning)."""
    ckpt = torch.load(checkpoint, map_location="cpu")
    if ckpt["model"] != model_name:
        raise ValueError(
            f"{checkpoint} holds a {ckpt['model']!r} model, not {model_name!r}"
        )
    model.load_state_dict(ckpt["state_dict"])


def pick_device() -> torch.device:
    """Intel GPU (xpu) or Apple GPU (mps) if this PyTorch build has it, else CPU."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
