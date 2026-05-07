"""RestoreRank ensemble + leaderboard.

Reads the unified CSV produced by `compute_baselines.py`:

    out_root/scores/baselines.csv

Computes the RestoreRank score (mean batch-percentile rank of three
sources) and prints AUC / TPR@1% / TPR@0.1% / ASR for every baseline
column plus RestoreRank itself.

Usage:
    python -m mia.restore_rank --out_root /path/to/exp_root
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# allow `python mia/restore_rank.py` from the repo root
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


SOURCES = ["rg_psnr", "mink_pixel_low10", "selfsim_mse_neg"]


def metrics(score: np.ndarray, label: np.ndarray) -> dict[str, float] | None:
    mask = ~np.isnan(score)
    if mask.sum() < 6 or len(np.unique(label[mask])) < 2:
        return None
    s, y = score[mask], label[mask]
    auc_raw = roc_auc_score(y, s)
    s_use = s if auc_raw >= 0.5 else -s        # directional max(AUC, 1 − AUC)
    auc = roc_auc_score(y, s_use)
    fpr, tpr, _ = roc_curve(y, s_use)
    tpr1 = float(np.interp(0.01, fpr, tpr))
    tpr01 = float(np.interp(0.001, fpr, tpr))
    bal = (tpr + (1 - fpr)) / 2
    return {"auc": float(auc), "tpr1": tpr1, "tpr01": tpr01, "asr": float(bal.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=Path, required=True)
    args = ap.parse_args()

    csv = args.out_root / "scores" / "baselines.csv"
    df = pd.read_csv(csv, dtype={"image_id": str})

    # Compute RestoreRank: mean of the 3 sources' batch percentile ranks.
    # mink_pixel_low10 is already negated by the baseline (so higher = member-like).
    missing = [c for c in SOURCES if c not in df.columns]
    if missing:
        raise SystemExit(f"baselines.csv missing required columns for RestoreRank: {missing}")
    ranks = df[SOURCES].rank(method="average", pct=True)
    df["restore_rank"] = ranks.mean(axis=1)

    score_cols = [c for c in df.columns if c not in ("image_id", "split", "label")]
    y = df["label"].to_numpy()

    rows = []
    for col in score_cols:
        m = metrics(df[col].to_numpy(), y)
        if m is None:
            continue
        rows.append({"score": col, **m})
    rows.sort(key=lambda r: r["auc"], reverse=True)

    print()
    print("=" * 78)
    print(f"  {'score':32s}  {'AUC':>7s}  {'TPR@1%':>8s}  {'TPR@.1%':>8s}  {'ASR':>7s}")
    print("=" * 78)
    for r in rows:
        marker = "  <- ours" if r["score"] == "restore_rank" else ""
        print(f"  {r['score']:32s}  {r['auc']:>7.4f}  {r['tpr1']:>8.4f}  "
              f"{r['tpr01']:>8.4f}  {r['asr']:>7.4f}{marker}")
    print("=" * 78)
    print(f"\n{len(rows)} scoring methods (1 ensemble + {len(rows) - 1} baselines), "
          f"sorted by AUC descending.")

    out_score = args.out_root / "scores" / "restore_rank.csv"
    df[["image_id", "split", "label", *SOURCES, "restore_rank"]].to_csv(out_score, index=False)
    out_metrics = args.out_root / "leaderboard.csv"
    pd.DataFrame(rows).to_csv(out_metrics, index=False)
    print(f"\nwrote {out_score}")
    print(f"wrote {out_metrics}")


if __name__ == "__main__":
    main()
