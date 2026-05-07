"""Shared image-loading helpers.

All baselines work in float32 [0, 1] RGB and assume the three images are
already aligned. If two images differ in spatial size we crop to the
intersection (top-left), which is rare but handles SR-style mismatches.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_float01(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def align(*imgs: np.ndarray) -> tuple[np.ndarray, ...]:
    if len({i.shape for i in imgs}) == 1:
        return imgs
    h = min(i.shape[0] for i in imgs)
    w = min(i.shape[1] for i in imgs)
    return tuple(i[:h, :w] for i in imgs)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = align(a, b)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def residual_gray(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| averaged across RGB → (H, W) float32 in [0, 1]."""
    a, b = align(a, b)
    return np.abs(a - b).mean(axis=-1).astype(np.float32)
