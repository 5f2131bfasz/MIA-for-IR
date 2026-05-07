"""Registry primitives for the baseline modules.

A baseline is a callable that consumes one image triplet and returns a dict
of `{column_name: float}`. The runner iterates over all enabled baselines per
image; the registry's job is just bookkeeping.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class BaselineCtx:
    """Per-call context passed to every baseline.

    Attributes:
        image_id: image stem (string).
        device:   "cuda" / "cpu". Most baselines ignore this; the structural
                  ones use it for torch ops.
        cache:    a dict scoped to one image, useful for memoising shared
                  intermediates (e.g. the residual map). Cleared between images.
    """
    image_id: str
    device: str = "cpu"
    cache: dict = field(default_factory=dict)


@dataclass
class BaselineSpec:
    name: str                                              # short, registry key
    columns: list[str]                                     # CSV columns this baseline writes
    compute: Callable[[np.ndarray, np.ndarray, np.ndarray, BaselineCtx], dict[str, float]]
    needs: tuple[str, ...] = ("low", "high", "restored")   # which inputs are required
    optional_dep: str | None = None                        # human-readable extra (e.g. "lpips")
    notes: str = ""


REGISTRY: dict[str, BaselineSpec] = {}


def register(spec: BaselineSpec) -> None:
    if spec.name in REGISTRY:
        raise ValueError(f"baseline {spec.name!r} already registered")
    REGISTRY[spec.name] = spec


def ALL_COLUMNS() -> list[str]:  # noqa: N802 (function-as-constant)
    cols: list[str] = []
    for name in REGISTRY:
        for c in REGISTRY[name].columns:
            if c not in cols:
                cols.append(c)
    return cols
