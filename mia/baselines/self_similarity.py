"""Patch self-similarity structure leak.

A memorised (member) restoration not only matches GT pointwise but also
reproduces GT's *internal* patch-to-patch geometry. We sample N=64 patches
at fixed locations from both restored and GT, build pairwise distance
matrices S_rest and S_gt (64 × 64 each), and compare them three ways:

  selfsim_mse_neg       — negated MSE between S_rest and S_gt (RestoreRank source).
  selfsim_topk_overlap  — fraction of top-K NN-graph edges shared (K=8).
  selfsim_diag_corr     — Pearson correlation of flattened distance matrices.

All three are oriented so that "higher = more member-like".

Per-image patch coordinates are deterministic (`hash(image_id) % 2**32`)
so that restored and GT see identical sampling locations.
"""
from __future__ import annotations

import numpy as np

from mia.baselines._image import align
from mia.baselines._registry import BaselineCtx, BaselineSpec, register


N_PATCHES = 64
PATCH_SIZE = 7
TOPK = 8


def _sample_indices(H: int, W: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed & 0xFFFFFFFF)
    P = PATCH_SIZE
    tops = rng.randint(0, max(1, H - P + 1), size=n)
    lefts = rng.randint(0, max(1, W - P + 1), size=n)
    return tops, lefts


def _gather_patches(img: np.ndarray, tops: np.ndarray, lefts: np.ndarray) -> np.ndarray:
    P = PATCH_SIZE
    out = np.empty((len(tops), P * P * img.shape[-1]), dtype=np.float32)
    for i, (t, l) in enumerate(zip(tops, lefts)):
        out[i] = img[t:t + P, l:l + P, :].reshape(-1)
    return out


def _pairwise(X: np.ndarray) -> np.ndarray:
    d2 = (X * X).sum(axis=1, keepdims=True) + (X * X).sum(axis=1) - 2 * X @ X.T
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2, dtype=np.float32)


def _compute(low, high, rest, ctx):
    rest, high = align(rest, high)
    H, W = rest.shape[:2]
    seed = hash(ctx.image_id) % (2 ** 32)
    tops, lefts = _sample_indices(H, W, N_PATCHES, seed)

    P_rest = _gather_patches(rest, tops, lefts)
    P_gt = _gather_patches(high, tops, lefts)
    S_rest = _pairwise(P_rest)
    S_gt = _pairwise(P_gt)

    mse_neg = float(-np.mean((S_rest - S_gt) ** 2))

    K = min(TOPK, N_PATCHES - 1)
    nn_rest = np.argpartition(S_rest, K + 1, axis=1)[:, 1:K + 1]
    nn_gt = np.argpartition(S_gt, K + 1, axis=1)[:, 1:K + 1]
    overlap = float(np.mean([
        len(set(a) & set(b)) / K for a, b in zip(nn_rest, nn_gt)
    ]))

    a, b = S_rest.flatten(), S_gt.flatten()
    if a.std() < 1e-12 or b.std() < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(a, b)[0, 1])

    return {
        "selfsim_mse_neg": mse_neg,
        "selfsim_topk_overlap": overlap,
        "selfsim_diag_corr": corr,
    }


register(BaselineSpec(
    name="self_similarity",
    columns=["selfsim_mse_neg", "selfsim_topk_overlap", "selfsim_diag_corr"],
    compute=_compute,
    notes="64 × 7×7 patch self-similarity matrices; deterministic per-image sampling.",
))
