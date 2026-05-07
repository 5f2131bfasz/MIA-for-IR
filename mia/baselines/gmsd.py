"""GMSD (Gradient-Magnitude Similarity Deviation, Xue et al., TIP 2014)
borrowed from the IQA literature as an MIA score.

GMSD is a perceptual distortion metric — for two aligned images it
returns a small value when their gradient-magnitude maps agree everywhere
and a larger value when they disagree somewhere. Members of the training
set should have *lower* GMSD (the model reproduces the gradient field
faithfully); we negate so that "higher = more member-like".

Implementation is a faithful NumPy port of the reference C code in
Xue 2014 §III.A — Prewitt gradients, magnitude similarity map at
T = 170/255², then standard deviation across pixels.
"""
from __future__ import annotations

import numpy as np

from mia.baselines._image import align
from mia.baselines._registry import BaselineCtx, BaselineSpec, register


_T = (170.0 / (255.0 ** 2))   # constant from Xue 2014 §III


_PX = (1.0 / 3.0) * np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
_PY = _PX.T


def _gray(img: np.ndarray) -> np.ndarray:
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)


def _conv2_same(g: np.ndarray, k: np.ndarray) -> np.ndarray:
    p = np.pad(g, 1, mode="edge")
    out = np.zeros_like(g)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out += k[dy + 1, dx + 1] * p[1 + dy:1 + dy + g.shape[0],
                                         1 + dx:1 + dx + g.shape[1]]
    return out


def _grad_mag(g: np.ndarray) -> np.ndarray:
    gx = _conv2_same(g, _PX)
    gy = _conv2_same(g, _PY)
    return np.sqrt(gx * gx + gy * gy)


def _compute(low, high, rest, ctx):
    rest, high = align(rest, high)
    m_r = _grad_mag(_gray(rest))
    m_g = _grad_mag(_gray(high))
    gms = (2.0 * m_r * m_g + _T) / (m_r * m_r + m_g * m_g + _T)
    gmsd = float(gms.std())
    return {"gmsd_neg": -gmsd}


register(BaselineSpec(
    name="gmsd",
    columns=["gmsd_neg"],
    compute=_compute,
    notes="Xue 2014 TIP gradient-magnitude similarity deviation (negated for MIA).",
))
