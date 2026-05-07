"""RestoreTail (P2) — non-member-calibrated extension of RestoreRank.

Given a small NM_aux calibration set (see `data_split/CALIBRATION.md`),
RestoreTail combines two ingredients into a decile-stratified, rank-
preserving rerank:

  Backbone b(i)        — Bagged QR-MIA on hand-crafted clean image features.
                         Strong AUC, weak low-FPR TPR.
  Tail detector t(i)   — RestoreRank-source-conditioned local p-value of
                         a Conformal/EVT/bin-recalibrated Cauchy combination.
                         Weak AUC, strong low-FPR TPR.

Final score = decile_index_by_b + 0.99 · within_decile_rank_by_t.
The α = 0.99 factor mathematically guarantees no cross-decile reordering,
so AUC cannot fall below the binned-backbone AUC while the within-decile
rerank by `t` lifts the low-FPR TPR.

Inputs (CSVs produced by other scripts in this repo):
  scores/baselines.csv       (l1, psnr, mink_pixel_low10, selfsim_mse_neg, ...)
  scores/clean_features.csv  (clean_brightness, clean_dark_channel, ...)

Outputs:
  scores/restore_tail.csv               per-image score + diagnostics
  restore_tail_metrics.csv              AUC / TPR@1% / TPR@.1% / ASR
  restore_tail_intermediate/*.csv       per-stage scores (Bagged QR, Conformal,
                                          EVT, bin-recal, Cauchy, adaptive-k)

Usage:
  python -m mia.restore_tail \
      --out_root        /path/to/exp_root \
      --nm_aux_ids_file data_split/lol_v1_nm_aux.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

# allow `python mia/restore_tail.py`
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from mia.calibration import (                                    # noqa: E402
    SEED,
    build_masks,
    cauchy_combination,
    empirical_tail_pvalue,
    evaluate,
    neglog_pvalue,
    split_nm_aux,
)


# ============================================================
# Constants (paper §3 hyper-parameters; do not tune at attack time)
# ============================================================

N_BAGS = 10
SUBSAMPLE = 0.7
ALPHA_MEDIAN = 0.5
GBR_KW = dict(n_estimators=80, max_depth=3, learning_rate=0.05)
K_FOLD = 5
EVT_TAIL_FRAC = 0.10                # top 10 % of NM_aux defines GPD threshold
EVT_MIN_NAUX = 300                  # below this, fall back to empirical p
BIN_RECAL_K = 4                     # quartile bins on RestoreRank sources
ADAPTIVE_K_RATIO = 0.15             # k = max(30, 0.15 · |NM_aux|)
ADAPTIVE_K_MIN = 30
DECILE_K = 10                       # K = 10 deciles in the final rerank
ALPHA_GLUE = 0.99                   # rank-preservation factor


# ============================================================
# Inputs
# ============================================================

CLEAN_FEATURE_COLS = ["clean_brightness", "clean_dark_channel",
                      "clean_edge_density", "clean_freq_entropy", "clean_texture"]
RR_SOURCE_COLS = ["rg_psnr", "mink_pixel_low10", "selfsim_mse_neg"]


def _load_inputs(out_root: Path) -> pd.DataFrame:
    """Merge baselines.csv + clean_features.csv on image_id."""
    base = pd.read_csv(out_root / "scores" / "baselines.csv", dtype={"image_id": str})
    feats = pd.read_csv(out_root / "scores" / "clean_features.csv", dtype={"image_id": str})
    df = base.merge(feats[["image_id", *CLEAN_FEATURE_COLS]], on="image_id", how="inner")
    missing = [c for c in (*RR_SOURCE_COLS, *CLEAN_FEATURE_COLS, "l1") if c not in df.columns]
    if missing:
        raise SystemExit(f"missing input columns: {missing}")
    return df


def _read_id_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


# ============================================================
# Stage 1 — Backbone: Bagged QR-MIA on clean features
# ============================================================

def bagged_qr_backbone(X: np.ndarray, y: np.ndarray, aux_mask: np.ndarray) -> np.ndarray:
    """Bootstrap-aggregated quantile regression on NM_aux.

    For each of `N_BAGS` bootstrap subsamples of NM_aux, fit a GBR at the
    median quantile (alpha=0.5) and predict on the *full* pool. The
    backbone score is the mean residual `y - q_hat` across bags.

    Pre-registered direction: HIGH residual → MEMBER-like (because L1 is
    stored sign-flipped in baselines.csv, so member's L1 is higher than
    NM_aux predicts).
    """
    aux_X, aux_y = X[aux_mask], y[aux_mask]
    n_aux = len(aux_y)
    if n_aux < 30:
        raise SystemExit(f"|NM_aux|={n_aux} < 30; backbone not meaningful")
    rng = np.random.default_rng(SEED)
    n_sub = max(20, int(n_aux * SUBSAMPLE))
    resid_acc = np.zeros(len(y))
    for b in range(N_BAGS):
        idx = rng.choice(n_aux, size=n_sub, replace=True)
        gbr = GradientBoostingRegressor(loss="quantile", alpha=ALPHA_MEDIAN,
                                          random_state=SEED + b, **GBR_KW)
        gbr.fit(aux_X[idx], aux_y[idx])
        resid_acc += y - gbr.predict(X)
    return resid_acc / N_BAGS


# ============================================================
# Stage 2 — Conformal QR residual (input to the tail detector)
# ============================================================

def conformal_qr_residual(X: np.ndarray, y: np.ndarray,
                          aux_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """K-fold cross-fit QR residuals on NM_aux + final-fit residuals on all rows.

    Returns:
      oof_resid:  (|NM_aux|,) out-of-fold residuals on NM_aux (for empirical
                  p-value calibration of the next stage).
      resid_all:  (N,) residuals on the full pool from a QR fit on all NM_aux.
    """
    aux_X, aux_y = X[aux_mask], y[aux_mask]
    n_aux = len(aux_y)
    K = K_FOLD if n_aux >= 100 else max(2, n_aux // 15)
    oof_resid = np.zeros(n_aux)
    kf = KFold(n_splits=K, shuffle=True, random_state=SEED)
    for fold_idx, (tr, te) in enumerate(kf.split(aux_X)):
        gbr = GradientBoostingRegressor(loss="quantile", alpha=ALPHA_MEDIAN,
                                          random_state=SEED + fold_idx, **GBR_KW)
        gbr.fit(aux_X[tr], aux_y[tr])
        oof_resid[te] = aux_y[te] - gbr.predict(aux_X[te])
    gbr_full = GradientBoostingRegressor(loss="quantile", alpha=ALPHA_MEDIAN,
                                          random_state=SEED, **GBR_KW)
    gbr_full.fit(aux_X, aux_y)
    resid_all = y - gbr_full.predict(X)
    return oof_resid, resid_all


# ============================================================
# Stage 3 — EVT (GPD) tail fit on the conformal residual
# ============================================================

def _fit_gpd(excesses: np.ndarray) -> tuple[float, float]:
    if len(excesses) < 10:
        return float(excesses.std() + 1e-9), 0.0
    try:
        from scipy.stats import genpareto                        # noqa: WPS433
        xi, _, sigma = genpareto.fit(excesses, floc=0)
        return float(sigma), float(xi)
    except Exception:
        return float(excesses.std() + 1e-9), 0.0


def evt_tail_pvalue(resid_all: np.ndarray, oof_resid: np.ndarray) -> np.ndarray:
    """Generalised-Pareto extrapolated tail p-value with empirical fallback."""
    n_aux = len(oof_resid)
    if n_aux < EVT_MIN_NAUX:
        return empirical_tail_pvalue(resid_all, oof_resid, tail="high")
    u = float(np.quantile(oof_resid, 1 - EVT_TAIL_FRAC))
    excess = oof_resid[oof_resid > u] - u
    sigma, xi = _fit_gpd(excess)
    p_above_u = float((oof_resid > u).mean())
    excess_q = np.where(resid_all > u, resid_all - u, 0.0)
    if abs(xi) < 1e-6:
        cond = np.exp(-excess_q / sigma)
    else:
        base = np.clip(1.0 + xi * excess_q / sigma, 1e-12, None)
        cond = base ** (-1.0 / xi)
    p = np.where(resid_all > u, p_above_u * cond, 1.0)
    # rows below u: fall back to empirical p
    below = resid_all <= u
    if below.any():
        p[below] = empirical_tail_pvalue(resid_all[below], oof_resid, tail="high")
    return np.clip(p, 1e-300, 1.0)


# ============================================================
# Stage 4 — Bin recalibration on RestoreRank sources
# ============================================================

def bin_recalibrate(score: np.ndarray, source: np.ndarray,
                    aux_mask: np.ndarray, K: int = BIN_RECAL_K) -> np.ndarray:
    """Quartile NM_aux by `source`; within each bin recompute upper-tail p.

    For an image whose `source` value falls in bin `b`, the recalibrated
    p-value is the empirical upper-tail p of `score` against the NM_aux
    rows that *also* fall in bin `b`. This decorrelates the tail
    detector from the bulk ordering induced by `source`.

    Returns: -log p (higher → more member-like).
    """
    aux_src = source[aux_mask]
    qs = np.quantile(aux_src, np.linspace(0, 1, K + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    bin_idx = np.digitize(source, qs[1:-1], right=False)
    out_p = np.ones(len(score))
    for b in range(K):
        bin_aux = aux_mask & (bin_idx == b)
        bin_eval = bin_idx == b
        if not bin_aux.any() or not bin_eval.any():
            continue
        aux_bin = score[bin_aux]
        if len(aux_bin) < 5:
            aux_bin = score[aux_mask]      # bin too thin → fall back to global aux
        out_p[bin_eval] = empirical_tail_pvalue(score[bin_eval], aux_bin, tail="high")
    return neglog_pvalue(out_p)


# ============================================================
# Stage 5 — Adaptive-k local p-value over RestoreRank sources
# ============================================================

def adaptive_k_local_pvalue(s: np.ndarray, sources: np.ndarray,
                             aux_mask: np.ndarray) -> np.ndarray:
    """For each query find its k nearest NM_aux neighbours in `sources` and
    return the local empirical upper-tail p of `s` against those neighbours.

    `sources` is (N, 3) — typically the NM_aux-empirical-percentile transports
    of (rg_psnr, mink_low10, selfsim_mse_neg); see RestoreRank §2.
    """
    aux_idx = np.where(aux_mask)[0]
    aux_n = len(aux_idx)
    k = max(ADAPTIVE_K_MIN, int(ADAPTIVE_K_RATIO * aux_n))
    Z_aux = sources[aux_idx]
    s_aux = s[aux_idx]
    p_local = np.zeros(len(s))
    for i in range(len(s)):
        d2 = ((Z_aux - sources[i, :]) ** 2).sum(axis=1)
        nn = np.argpartition(d2, min(k, aux_n - 1))[:k]
        s_nn = s_aux[nn]
        p_local[i] = ((s_nn >= s[i]).sum() + 1) / (k + 1)
    return np.clip(p_local, 1e-300, 1.0)


# ============================================================
# Stage 6 — Decile rerank (the final RestoreTail score)
# ============================================================

def _rank_nm(s: np.ndarray, aux_mask: np.ndarray) -> np.ndarray:
    """Empirical NM_aux upper-tail percentile of `s` — i.e. `\\hat s` in the paper."""
    return 1.0 - empirical_tail_pvalue(s, s[aux_mask], tail="high")


def decile_rerank(b_score: np.ndarray, t_score: np.ndarray,
                  aux_mask: np.ndarray) -> np.ndarray:
    """RestoreTail final score (transductive variant, paper §3.3.4–6)."""
    b_pct = _rank_nm(b_score, aux_mask)
    t_pct = _rank_nm(t_score, aux_mask)
    decile = np.clip((b_pct * DECILE_K).astype(int), 0, DECILE_K - 1)
    score = decile.astype(float)
    for d in range(DECILE_K):
        m = decile == d
        if not m.any():
            continue
        # within-decile rank in [0, 1)
        order = np.argsort(np.argsort(t_pct[m])) / max(1, m.sum())
        score[m] = d + ALPHA_GLUE * order
    return score / DECILE_K


def decile_rerank_per_query(b_score: np.ndarray, t_score: np.ndarray,
                             aux_mask: np.ndarray) -> np.ndarray:
    """Per-query variant: within-decile rank uses NM_aux empirical
    percentile of `t_score` (no cross-query coupling)."""
    b_pct = _rank_nm(b_score, aux_mask)
    decile = np.clip((b_pct * DECILE_K).astype(int), 0, DECILE_K - 1)
    score = decile.astype(float)
    for d in range(DECILE_K):
        m = decile == d
        if not m.any():
            continue
        # NM_aux samples in this decile only
        decile_aux = aux_mask & (decile == d)
        if decile_aux.any():
            t_aux_in_d = t_score[decile_aux]
            local_p = empirical_tail_pvalue(t_score[m], t_aux_in_d, tail="high")
        else:
            local_p = empirical_tail_pvalue(t_score[m], t_score[aux_mask], tail="high")
        order = 1.0 - local_p
        score[m] = d + ALPHA_GLUE * order
    return score / DECILE_K


# ============================================================
# Driver
# ============================================================

def run(out_root: Path, nm_aux_ids: list[str], save_intermediates: bool = True) -> None:
    df = _load_inputs(out_root)
    aux_mask, eval_mask = build_masks(df["image_id"].astype(str).tolist(),
                                       df["label"].to_numpy(), nm_aux_ids)
    print(f"|NM_aux|={int(aux_mask.sum())}, |E|={int(eval_mask.sum())} "
          f"(M={(df['label']==1).sum()}, NM_eval={(df['label']==0).sum()-aux_mask.sum()})")

    X = df[CLEAN_FEATURE_COLS].to_numpy(dtype=float)
    y = df["l1"].to_numpy(dtype=float)
    sources = df[RR_SOURCE_COLS].to_numpy(dtype=float)
    labels = df["label"].to_numpy()

    print("[1/6] Bagged QR backbone")
    b = bagged_qr_backbone(X, y, aux_mask)

    print("[2/6] Conformal QR residual")
    oof_resid, resid_all = conformal_qr_residual(X, y, aux_mask)
    p_conf = empirical_tail_pvalue(resid_all, oof_resid, tail="high")

    print("[3/6] EVT (GPD) tail of conformal residual")
    p_evt = evt_tail_pvalue(resid_all, oof_resid)

    print("[4/6] RestoreRank-source bin recalibration of conformal + EVT p-values")
    # use mink_pixel_low10 as the recalibration source (median of the 3 RR sources by AUC)
    rr_axis = sources[:, 1]
    nlp_conf_recal = bin_recalibrate(neglog_pvalue(p_conf), rr_axis, aux_mask)
    nlp_evt_recal = bin_recalibrate(neglog_pvalue(p_evt), rr_axis, aux_mask)
    # back to p-values (for Cauchy)
    p_conf_recal = np.exp(-nlp_conf_recal)
    p_evt_recal = np.exp(-nlp_evt_recal)

    print("[5/6] Cauchy combination + adaptive-k local p-value")
    p_cauchy = cauchy_combination(np.column_stack([p_conf_recal, p_evt_recal]))
    nlp_cauchy = neglog_pvalue(p_cauchy)
    # NM_aux-empirical-percentile transport of the 3 RR sources (for adaptive-k neighbourhood)
    Z = np.column_stack([_rank_nm(sources[:, j], aux_mask) for j in range(sources.shape[1])])
    p_t = adaptive_k_local_pvalue(nlp_cauchy, Z, aux_mask)
    t = neglog_pvalue(p_t)

    print("[6/6] Decile rerank (transductive)")
    r_tail = decile_rerank(b, t, aux_mask)
    r_tail_pq = decile_rerank_per_query(b, t, aux_mask)

    # ----------------------------------------------------------
    # Write outputs
    # ----------------------------------------------------------
    out_csv = out_root / "scores" / "restore_tail.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out = df[["image_id", "split", "label"]].copy()
    out["bagged_qr_backbone"] = b
    out["tail_detector"] = t
    out["restore_tail"] = r_tail
    out["restore_tail_per_query"] = r_tail_pq
    out.to_csv(out_csv, index=False)

    if save_intermediates:
        inter_dir = out_root / "restore_tail_intermediate"
        inter_dir.mkdir(exist_ok=True)
        for name, vec in (("conformal_qr", neglog_pvalue(p_conf)),
                           ("evt_tail", neglog_pvalue(p_evt)),
                           ("conformal_qr_bin_recal", nlp_conf_recal),
                           ("evt_tail_bin_recal", nlp_evt_recal),
                           ("cauchy_combo", nlp_cauchy)):
            pd.DataFrame({"image_id": df["image_id"], "split": df["split"],
                          "label": df["label"], "score_member_like": vec}).to_csv(
                inter_dir / f"{name}.csv", index=False)

    # ----------------------------------------------------------
    # Leaderboard
    # ----------------------------------------------------------
    rows = []
    print()
    print("=" * 78)
    print(f"  {'method':32s}  {'AUC':>7s}  {'TPR@1%':>8s}  {'TPR@.1%':>8s}  {'ASR':>7s}")
    print("=" * 78)
    for name, vec in (("Bagged QR backbone (b)", b),
                       ("Conformal QR residual", neglog_pvalue(p_conf)),
                       ("EVT tail",                neglog_pvalue(p_evt)),
                       ("Cauchy(conf-recal, evt-recal)", nlp_cauchy),
                       ("Adaptive-k tail detector (t)", t),
                       ("RestoreTail (per-query, ours)",  r_tail_pq),
                       ("RestoreTail (transductive, ours)", r_tail)):
        m = evaluate(vec, labels, eval_mask)
        if m["AUC"] is None:
            continue
        marker = "  <- ours" if "RestoreTail" in name else ""
        print(f"  {name:32s}  {m['AUC']:>7.4f}  "
              f"{m['TPR1'] or 0:>8.4f}  {m['TPR01'] or 0:>8.4f}  "
              f"{m['ASR'] or 0:>7.4f}{marker}")
        rows.append({"method": name, **{k: v for k, v in m.items()
                                           if v is None or isinstance(v, (int, float))}})
    print("=" * 78)
    print(f"\nProtocol: NM_aux = {int(aux_mask.sum())} non-members, eval pool E = M ∪ NM_eval "
          f"({int(eval_mask.sum())} images)")
    print(f"Min calibratable FPR ≈ {1 / (int(aux_mask.sum()) + 1):.4f}")

    pd.DataFrame(rows).to_csv(out_root / "restore_tail_metrics.csv", index=False)
    print(f"\nwrote {out_csv}")
    print(f"wrote {out_root / 'restore_tail_metrics.csv'}")
    if save_intermediates:
        print(f"wrote {out_root / 'restore_tail_intermediate'}/*.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=Path, required=True,
                    help="Same out_root used by compute_baselines.py + clean_features.py.")
    ap.add_argument("--nm_aux_ids_file", type=Path, required=True,
                    help="Text file with NM_aux image_ids, one per line "
                         "(e.g. data_split/lol_v1_nm_aux.txt).")
    ap.add_argument("--no_intermediates", action="store_true",
                    help="Skip writing the per-stage intermediate CSVs.")
    args = ap.parse_args()
    nm_aux = _read_id_list(args.nm_aux_ids_file)
    run(args.out_root, nm_aux, save_intermediates=not args.no_intermediates)


if __name__ == "__main__":
    main()
