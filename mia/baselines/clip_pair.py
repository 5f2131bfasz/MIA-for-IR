"""CLIP-based degrade-restore cosine (Fu et al., TIFS 2025 DRC adapted).

DRC compares CLIP embeddings of the *degraded* input and the *restored*
output: if the model preserved the semantic content of the input
(typical of training-set members, which the model was driven to fit
exactly), the cosine similarity is high.

This baseline needs the optional `clip` package (`pip install
git+https://github.com/openai/CLIP.git`). If unavailable the column is
left as NaN and the runner skips it on aggregation.
"""
from __future__ import annotations

import numpy as np

from mia.baselines._registry import BaselineCtx, BaselineSpec, register


_clip_state = {}   # device -> (model, preprocess)


def _ensure_clip(device: str):
    if device in _clip_state:
        return _clip_state[device]
    try:
        import clip      # type: ignore
        import torch     # type: ignore
        from PIL import Image  # type: ignore
        model, preprocess = clip.load("ViT-B/32", device=device)
        _clip_state[device] = (model, preprocess, torch, Image)
        return _clip_state[device]
    except ImportError:
        _clip_state[device] = None
        return None


def _embed(arr: np.ndarray, device: str) -> "np.ndarray | None":
    state = _ensure_clip(device)
    if state is None:
        return None
    model, preprocess, torch, Image = state
    img = Image.fromarray((arr * 255.0).clip(0, 255).astype(np.uint8))
    with torch.no_grad():
        x = preprocess(img).unsqueeze(0).to(device)
        v = model.encode_image(x).float()
        v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    return v.cpu().numpy()[0]


def _compute(low, high, rest, ctx):
    a = _embed(low, ctx.device)
    b = _embed(rest, ctx.device)
    if a is None or b is None:
        return {"degrade_restore_cos": float("nan")}
    return {"degrade_restore_cos": float(np.dot(a, b))}


register(BaselineSpec(
    name="degrade_restore_cos",
    columns=["degrade_restore_cos"],
    compute=_compute,
    optional_dep="clip (pip install git+https://github.com/openai/CLIP.git)",
    notes="Fu 2025 TIFS DRC: cos(CLIP(degraded), CLIP(restored)).",
))
