"""Baseline registry.

Importing this package triggers each module's `register(...)` call so that
`REGISTRY` is populated. Look up baselines by short name from any caller:

    from mia.baselines import REGISTRY, ALL_COLUMNS
    spec = REGISTRY["mink_pixel"]
    rows = [spec.compute(low, high, restored, ctx={...}) for ...]
"""
from mia.baselines._registry import REGISTRY, ALL_COLUMNS, BaselineSpec, register  # noqa: F401

# Import order is irrelevant; each module self-registers.
from mia.baselines import (  # noqa: E402, F401
    pixel,
    difficulty,
    mink_pixel,
    freq_band,
    self_similarity,
    edge_coherence,
    gmsd,
    clip_pair,
)

# Eager-import every module above triggers the `register(...)` calls in each.
# 20 score columns total; full list:
#   l1, l2, psnr, ssim, lpips,
#   deg_clean_psnr, rg_psnr,
#   mink_pixel_low10, mink_pixel_low20, mink_pixel_low50,
#   freq_band_low, freq_band_mid, freq_band_high,
#   selfsim_mse_neg, selfsim_topk_overlap, selfsim_diag_corr,
#   edge_coherence_sobel_iou, edge_coherence_grad_cosine,
#   gmsd_neg,
#   degrade_restore_cos
assert len(ALL_COLUMNS()) == 20, f"expected 20 score columns, got {len(ALL_COLUMNS())}"
