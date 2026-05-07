"""Edge / gradient coherence between restored and GT.

For a memorised image the model places fine high-frequency edges in
(almost) exactly the right spots, so the binarised Sobel-edge maps of
restored and GT overlap heavily and the per-pixel gradient vectors
(Gx, Gy) are nearly co-linear. Non-members get the rough brightness right
but smear / misplace fine edges, lowering both signals.

Outputs (both already "higher = more member-like"):
  edge_coherence_sobel_iou    — Jaccard of binary edge masks.
  edge_coherence_grad_cosine  — mean per-pixel cosine of (Gx, Gy) vectors.

We use a depth-2 NumPy Sobel implementation so the file has no OpenCV
dependency.
"""
from __future__ import annotations

import numpy as np

from mia.baselines._image import align
from mia.baselines._registry import BaselineCtx, BaselineSpec, register


_EDGE_THRESH = 0.15
_EPS = 1e-6


def _gray(img: np.ndarray) -> np.ndarray:
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)


_KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
_KY = _KX.T


def _conv2_same(g: np.ndarray, k: np.ndarray) -> np.ndarray:
    # 3x3 conv, replicate-padded so output shape matches input.
    p = np.pad(g, 1, mode="edge")
    out = np.zeros_like(g)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out += k[dy + 1, dx + 1] * p[1 + dy:1 + dy + g.shape[0],
                                         1 + dx:1 + dx + g.shape[1]]
    return out


def _sobel_xy(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _conv2_same(g, _KX), _conv2_same(g, _KY)


def _compute(low, high, rest, ctx):
    rest, high = align(rest, high)
    g_rest = _gray(rest)
    g_gt = _gray(high)

    gx_r, gy_r = _sobel_xy(g_rest)
    gx_g, gy_g = _sobel_xy(g_gt)
    mag_r = np.sqrt(gx_r * gx_r + gy_r * gy_r) / 5.656854249  # ~theoretical max
    mag_g = np.sqrt(gx_g * gx_g + gy_g * gy_g) / 5.656854249

    e_r = mag_r > _EDGE_THRESH
    e_g = mag_g > _EDGE_THRESH
    inter = float(np.logical_and(e_r, e_g).sum())
    union = float(np.logical_or(e_r, e_g).sum())
    iou = inter / union if union > 0 else 0.0

    dot = gx_r * gx_g + gy_r * gy_g
    n_r = np.sqrt(gx_r * gx_r + gy_r * gy_r)
    n_g = np.sqrt(gx_g * gx_g + gy_g * gy_g)
    cos = float((dot / (n_r * n_g + _EPS)).mean())

    return {
        "edge_coherence_sobel_iou": iou,
        "edge_coherence_grad_cosine": cos,
    }


register(BaselineSpec(
    name="edge_coherence",
    columns=["edge_coherence_sobel_iou", "edge_coherence_grad_cosine"],
    compute=_compute,
))
