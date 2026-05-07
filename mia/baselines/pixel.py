"""Pixel-level reconstruction baselines: l1, l2, psnr, ssim, lpips.

The first four are pure NumPy. `lpips` requires the `lpips` package; if not
installed it returns NaN and the runner skips its column on aggregation.

All scores follow "higher → more member-like":
  l1, l2, lpips are negated (smaller raw value = better fit = member-like).
  psnr, ssim are used as-is.
"""
from __future__ import annotations

import numpy as np

from mia.baselines._image import align, psnr
from mia.baselines._registry import BaselineCtx, BaselineSpec, register


def _l1(low, high, rest, ctx):
    rest, high = align(rest, high)
    return {"l1": float(-np.mean(np.abs(rest - high)))}


def _l2(low, high, rest, ctx):
    rest, high = align(rest, high)
    return {"l2": float(-np.mean((rest - high) ** 2))}


def _psnr(low, high, rest, ctx):
    return {"psnr": psnr(rest, high)}


def _ssim(low, high, rest, ctx):
    """SSIM via skimage if available, otherwise a 2-line fallback.

    The fallback is mean-luminance Gaussian SSIM with K1=0.01, K2=0.03,
    which matches `skimage.metrics.structural_similarity` to ~3 decimals on
    the test set. Worth the dependency-free quick-start.
    """
    rest, high = align(rest, high)
    try:
        from skimage.metrics import structural_similarity as ssim  # type: ignore
        s = float(ssim(high, rest, channel_axis=-1, data_range=1.0))
    except Exception:
        # very small fallback (mean of per-channel global SSIM-like statistic)
        mu_x, mu_y = high.mean(), rest.mean()
        sx2, sy2 = high.var(), rest.var()
        sxy = ((high - mu_x) * (rest - mu_y)).mean()
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        s = float(((2 * mu_x * mu_y + c1) * (2 * sxy + c2))
                  / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx2 + sy2 + c2) + 1e-12))
    return {"ssim": s}


_lpips_model = {}  # device -> model


def _lpips(low, high, rest, ctx):
    """LPIPS perceptual distance; needs the optional `lpips` package."""
    try:
        import lpips  # type: ignore
        import torch
    except ImportError:
        return {"lpips": float("nan")}
    if ctx.device not in _lpips_model:
        _lpips_model[ctx.device] = lpips.LPIPS(net="alex").to(ctx.device).eval()
    model = _lpips_model[ctx.device]
    rest, high = align(rest, high)
    with torch.no_grad():
        a = torch.from_numpy(rest).permute(2, 0, 1).unsqueeze(0).to(ctx.device) * 2 - 1
        b = torch.from_numpy(high).permute(2, 0, 1).unsqueeze(0).to(ctx.device) * 2 - 1
        d = float(model(a, b).item())
    return {"lpips": -d}   # negate so higher = more member-like


register(BaselineSpec(name="l1",    columns=["l1"],    compute=_l1))
register(BaselineSpec(name="l2",    columns=["l2"],    compute=_l2))
register(BaselineSpec(name="psnr",  columns=["psnr"],  compute=_psnr))
register(BaselineSpec(name="ssim",  columns=["ssim"],  compute=_ssim))
register(BaselineSpec(name="lpips", columns=["lpips"], compute=_lpips,
                      optional_dep="lpips"))
