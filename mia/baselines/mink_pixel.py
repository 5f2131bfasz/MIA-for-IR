"""Min-K %% Pixel residual (Shi et al., ICLR 2024 "Detecting Pretraining Data
via Min-K %% Probability", adapted from LLM token logprobs to dense
prediction).

For each image take the per-pixel residual `R = |restored - GT|` averaged
across RGB, flatten and sort ascending, then report the mean of the
lowest-k %% entries for k ∈ {10, 20, 50}. A memorised member is fitted
*almost perfectly* on the easy regions of the image, so its lowest-k %%
residuals are very close to zero; a non-member retains some non-trivial
residual even on easy pixels.

We negate so that "higher → more member-like" matches the rest of the
registry. RestoreRank uses `mink_pixel_low10` as one of its three sources.
"""
from __future__ import annotations

import math

import numpy as np

from mia.baselines._image import residual_gray
from mia.baselines._registry import BaselineCtx, BaselineSpec, register


KS = (0.10, 0.20, 0.50)


def _compute(low, high, rest, ctx):
    R = residual_gray(rest, high).reshape(-1)
    R.sort()
    out = {}
    for k in KS:
        n = max(1, int(math.floor(len(R) * k)))
        # negate so higher = more member-like
        out[f"mink_pixel_low{int(k * 100):02d}"] = float(-R[:n].mean())
    return out


register(BaselineSpec(
    name="mink_pixel",
    columns=[f"mink_pixel_low{int(k * 100):02d}" for k in KS],
    compute=_compute,
    notes="Shi 2024 ICLR Min-K %% adapted to per-pixel residual; k ∈ {10, 20, 50} %%.",
))
