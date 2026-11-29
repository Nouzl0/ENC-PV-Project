"""Training-time augmentation of the square crops (`train --augment`).

    basic  random shift and quarter turn of each crop, brightness/contrast per crop
    full   basic + horizontal flip, zoom, blur and noise per crop, and one colour
           change per photograph (hue, saturation, tint) that keeps light pieces
           light and dark pieces dark

Geometry works on the uint8 windows cut by `slice_squares`, photometry on the resized
crops of one photograph as floats in [0, 1] (BGR). All ranges are defined here.
"""

from __future__ import annotations

import cv2
import numpy as np

from enc_pv_project.squares import MAX_SCALE, SQUARE

LEVELS = ("basic", "full")

JITTER_SCALE = 0.2  # window cut around each crop is this much larger, for the shift
GAIN = (0.7, 1.3)  # x * gain + offset, per crop
OFFSET = (-0.1, 0.1)
# full only
FLIP_P = 0.5  # horizontal flip; with the quarter turns all 8 symmetries of a square
ZOOM = (0.9, 1.1)  # crop side factor
BLUR_P = 0.5
BLUR_SIGMA = (0.3, 1.2)  # px at the network input size
NOISE_SIGMA = (0.0, 0.04)
HUE_SHIFT = 180.0  # degrees, +/-; per photograph
SATURATION = (0.6, 1.4)  # factor, per photograph
TINT = (0.85, 1.15)  # per-channel gain, per photograph, normalised to mean 1


def check_level(level: str | None) -> None:
    if level is not None and level not in LEVELS:
        raise ValueError(f"unknown augmentation {level!r}, expected one of {LEVELS}")


def window(scale: float) -> tuple[float, int, int]:
    """(scale of the cut window, crop side px, largest shift px) for a crop scale."""
    big_scale = min(scale + JITTER_SCALE, MAX_SCALE)
    side = round(SQUARE * scale)
    return big_scale, side, (round(SQUARE * big_scale) - side) // 2


def geometric(
    tiles: np.ndarray, side: int, margin: int, level: str
) -> list[np.ndarray]:
    """Random `side` px crops of the (64, w, w, 3) windows centred on the squares.

    Shift up to `margin` px (grid errors) and a random quarter turn (at inference the
    grid starts at any board corner, so crops must not depend on it); `full` also
    scales the crop side
    by ZOOM (the shift shrinks so it stays inside the window) and flips it. The crops
    can differ in size; `crops_to_tensor` resizes them.
    """
    check_level(level)
    w = tiles.shape[1]
    crops = []
    for tile in tiles:
        s = min(round(side * np.random.uniform(*ZOOM)), w) if level == "full" else side
        m = min(margin, (w - s) // 2)
        y, x = (w - s) // 2 + np.random.randint(-m, m + 1, 2)
        crop = np.rot90(tile[y : y + s, x : x + s], np.random.randint(4))
        if level == "full" and np.random.rand() < FLIP_P:
            crop = crop[:, ::-1]
        crops.append(np.ascontiguousarray(crop))
    return crops


def _colour(x: np.ndarray) -> np.ndarray:
    """One hue, saturation and tint change for all crops of a photograph.

    Hue and saturation are changed in HSV, which keeps V (the largest channel), and
    the tint gains have mean 1, so the lightness difference between the two sides
    survives while pieces and board take another colour.
    """
    hsv = cv2.cvtColor(x.reshape(-1, x.shape[2], 3), cv2.COLOR_BGR2HSV)  # H in degrees
    hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-HUE_SHIFT, HUE_SHIFT)) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * np.random.uniform(*SATURATION), 0, 1)
    tint = np.random.uniform(*TINT, 3)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(x.shape) * (tint / tint.mean())


def photometric(x: np.ndarray, level: str) -> np.ndarray:
    """Augment the resized crops of one photograph, (N, S, S, 3) float32 in [0, 1]."""
    check_level(level)
    per_crop = (len(x), 1, 1, 1)
    if level == "full":
        x = _colour(x)
    x = x * np.random.uniform(*GAIN, per_crop) + np.random.uniform(*OFFSET, per_crop)
    if level == "full":
        x = x.astype(np.float32)
        for i in np.flatnonzero(np.random.rand(len(x)) < BLUR_P):
            x[i] = cv2.GaussianBlur(x[i], (0, 0), np.random.uniform(*BLUR_SIGMA))
        x = x + np.random.normal(0, 1, x.shape) * np.random.uniform(
            *NOISE_SIGMA, per_crop
        )
    return np.clip(x, 0.0, 1.0).astype(np.float32)
