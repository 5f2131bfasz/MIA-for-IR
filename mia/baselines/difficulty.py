"""Task-difficulty baselines.

`deg_clean_psnr` measures how degraded the input is, *before* the model
touches it: it's a proxy for how hard each query is. RestoreRank uses
`rg_psnr = psnr(rest, gt) - deg_clean_psnr` to remove that confound from
the membership signal — a member that was easy to restore should not look
member-like just because the restored image happens to have high PSNR.
"""
from __future__ import annotations

from mia.baselines._image import psnr
from mia.baselines._registry import BaselineCtx, BaselineSpec, register


def _deg_clean(low, high, rest, ctx):
    return {"deg_clean_psnr": psnr(low, high)}


def _rg(low, high, rest, ctx):
    p_rest = psnr(rest, high)
    p_deg = psnr(low, high)
    return {"rg_psnr": p_rest - p_deg}


register(BaselineSpec(name="deg_clean_psnr", columns=["deg_clean_psnr"], compute=_deg_clean))
register(BaselineSpec(name="rg_psnr",        columns=["rg_psnr"],        compute=_rg))
