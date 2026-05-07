"""Frequency-band residual (Lian et al., MICCAI 2025
"Frequency-Calibrated Membership Inference Attacks on Medical Image
Diffusion Models", adapted to deterministic IR).

Take the per-pixel residual, 2D-FFT it, shift DC to centre, then split the
spectrum into 3 radial bands (low / mid / high) at r = 1/3, 2/3 of the
normalised radius. Each band's mean magnitude is one score. Lian et al.
identify the *mid-band* as the strongest single channel for medical-image
MIA — we report all three and let the leaderboard sort it out.
"""
from __future__ import annotations

import numpy as np

from mia.baselines._image import residual_gray
from mia.baselines._registry import BaselineCtx, BaselineSpec, register


def _band_means(R: np.ndarray) -> tuple[float, float, float]:
    H, W = R.shape
    F = np.abs(np.fft.fftshift(np.fft.fft2(R)))
    cy, cx = H / 2.0, W / 2.0
    yy, xx = np.mgrid[:H, :W]
    rad = np.sqrt(((yy - cy) / cy) ** 2 + ((xx - cx) / cx) ** 2) / np.sqrt(2.0)
    masks = [rad < 1 / 3, (rad >= 1 / 3) & (rad < 2 / 3), rad >= 2 / 3]
    return tuple(float(F[m].mean()) if m.any() else float("nan") for m in masks)


def _compute(low, high, rest, ctx):
    R = residual_gray(rest, high)
    lo, mid, hi = _band_means(R)
    # All three are "lower magnitude → smaller residual → more member-like"
    return {
        "freq_band_low":  -lo,
        "freq_band_mid":  -mid,
        "freq_band_high": -hi,
    }


register(BaselineSpec(
    name="freq_band",
    columns=["freq_band_low", "freq_band_mid", "freq_band_high"],
    compute=_compute,
    notes="Lian 2025 MICCAI: 3 radial-band residual FFT magnitudes (mid is strongest).",
))
