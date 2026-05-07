"""Non-member auxiliary (NM_aux) calibration protocol.

This module implements the NM_aux split + the strict v5 evaluation
protocol that RestoreTail (and every other calibrated baseline) lives
under. See `data_split/CALIBRATION.md` for the full specification.

Public surface:
  split_nm_aux(non_member_ids)         -> (nm_aux_ids, nm_eval_ids)
  build_masks(image_ids, labels, nm_aux_ids)
                                       -> (aux_mask, eval_mask)
  empirical_tail_pvalue(query, aux, tail="high")
  neglog_pvalue(p, eps=1e-300)
  evaluate(member_like, labels, eval_mask)
                                       -> {"AUC", "TPR1", "TPR01", "ASR", ...}
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


NM_AUX_RATIO = 0.30
SEED = 42


# ----------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------

def split_nm_aux(non_member_ids: list, ratio: float = NM_AUX_RATIO,
                 seed: int = SEED) -> tuple[list, list]:
    """Carve NM_aux out of the non-member ID list.

    Step: sort → seed=42 permute → first `round(ratio * N)` IDs are
    NM_aux, the remainder is NM_eval.

    Returns: (nm_aux_ids, nm_eval_ids), both lists of the same type as
    the input IDs (str or int) and **sorted** for downstream stability.
    """
    ids_sorted = sorted(non_member_ids)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ids_sorted))
    n_aux = int(round(ratio * len(ids_sorted)))
    nm_aux = sorted(ids_sorted[i] for i in perm[:n_aux])
    nm_eval = sorted(ids_sorted[i] for i in perm[n_aux:])
    return nm_aux, nm_eval


def write_calibration_split(member_ids: list, non_member_ids: list,
                            out_dir: Path, name: str) -> None:
    """Write `<out_dir>/<name>_nm_aux.txt` and `<name>_nm_eval.txt`."""
    nm_aux, nm_eval = split_nm_aux(non_member_ids)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_nm_aux.txt").write_text("\n".join(map(str, nm_aux)) + "\n")
    (out_dir / f"{name}_nm_eval.txt").write_text("\n".join(map(str, nm_eval)) + "\n")
    print(f"  {len(nm_aux)} NM_aux + {len(nm_eval)} NM_eval -> {out_dir}")


# ----------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------

def build_masks(image_ids: list, labels: np.ndarray,
                nm_aux_ids: set | list) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks aligned to `image_ids`.

    Args:
      image_ids:    in-order list of strings/ints.
      labels:       (N,) int array, 1 = member, 0 = non-member.
      nm_aux_ids:   collection of IDs that should sit in NM_aux.

    Returns:
      aux_mask:  True for non-members in NM_aux (used to fit calibrators).
      eval_mask: True for the eval pool E = M ∪ NM_eval (used to score).
    """
    aux_set = {str(x) for x in nm_aux_ids}
    n = len(image_ids)
    aux_mask = np.zeros(n, dtype=bool)
    eval_mask = np.zeros(n, dtype=bool)
    for i, iid in enumerate(image_ids):
        s = str(iid)
        if labels[i] == 0 and s in aux_set:
            aux_mask[i] = True
        elif labels[i] == 1 or (labels[i] == 0 and s not in aux_set):
            eval_mask[i] = True
    return aux_mask, eval_mask


# ----------------------------------------------------------------------
# p-value primitives
# ----------------------------------------------------------------------

def empirical_tail_pvalue(query: np.ndarray, aux: np.ndarray,
                          tail: str = "high") -> np.ndarray:
    """Empirical tail p-value with add-one smoothing.

    tail="low":   p = (#{aux <= q} + 1) / (n + 1)  — query small ⇒ p small
    tail="high":  p = (#{aux >= q} + 1) / (n + 1)  — query large ⇒ p small
    tail="two":   two-sided around median(aux)
    """
    aux = aux[np.isfinite(aux)]
    n = len(aux)
    if n == 0:
        return np.full_like(query, np.nan, dtype=float)
    aux_sorted = np.sort(aux)
    if tail == "low":
        cnt = np.searchsorted(aux_sorted, query, side="right")
    elif tail == "high":
        cnt = n - np.searchsorted(aux_sorted, query, side="left")
    elif tail == "two":
        mu = np.median(aux)
        aux_dev = np.sort(np.abs(aux - mu))
        q_dev = np.abs(query - mu)
        cnt = n - np.searchsorted(aux_dev, q_dev, side="left")
    else:
        raise ValueError(f"unknown tail={tail!r}")
    return (cnt + 1.0) / (n + 1.0)


def neglog_pvalue(p: np.ndarray, eps: float = 1e-300) -> np.ndarray:
    return -np.log(np.clip(p, eps, 1.0))


def cauchy_combination(p_matrix: np.ndarray) -> np.ndarray:
    """Cauchy combination test (Liu & Xie 2020, JASA).

    For columns p_1, ..., p_K compute T = mean(tan((0.5 - p_k) * pi)) and
    map back to a p-value via the standard Cauchy CDF.
    """
    p = np.clip(p_matrix, 1e-15, 1 - 1e-15)
    T = np.mean(np.tan((0.5 - p) * np.pi), axis=1)
    # 1 - F(T) where F is Cauchy(0,1) CDF
    return 0.5 - np.arctan(T) / np.pi


# ----------------------------------------------------------------------
# AUC / TPR / ASR — pre-registered direction (no max(AUC, 1-AUC))
# ----------------------------------------------------------------------

def _ranks_with_ties(s: np.ndarray) -> np.ndarray:
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def auc_pre_registered(member_like: np.ndarray, labels: np.ndarray) -> float | None:
    finite = np.isfinite(member_like)
    s, l = member_like[finite], labels[finite]
    if len(np.unique(l)) < 2 or len(s) < 5:
        return None
    pos, neg = (l == 1).sum(), (l == 0).sum()
    if pos == 0 or neg == 0:
        return None
    ranks = _ranks_with_ties(s)
    return float((ranks[l == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def tpr_at_fpr(member_like: np.ndarray, labels: np.ndarray, target_fpr: float) -> float | None:
    finite = np.isfinite(member_like)
    s, l = member_like[finite], labels[finite]
    if len(np.unique(l)) < 2 or len(s) < 10:
        return None
    neg, pos = s[l == 0], s[l == 1]
    if len(neg) == 0 or len(pos) == 0:
        return None
    thr = np.quantile(neg, 1 - target_fpr)
    return float((pos >= thr).mean())


def asr_balanced(member_like: np.ndarray, labels: np.ndarray, n_splits: int = 5) -> float | None:
    """5-fold CV balanced accuracy with pre-registered direction."""
    from sklearn.model_selection import StratifiedKFold
    finite = np.isfinite(member_like)
    s, l = member_like[finite], labels[finite]
    if len(np.unique(l)) < 2 or len(s) < n_splits * 2:
        return None
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    accs = []
    for tr, te in skf.split(s.reshape(-1, 1), l):
        s_tr, l_tr, s_te, l_te = s[tr], l[tr], s[te], l[te]
        cand = np.unique(s_tr)
        if len(cand) > 256:
            cand = np.quantile(s_tr, np.linspace(0, 1, 256))
        best_acc, best_thr = 0.0, float(np.median(s_tr))
        for thr in cand:
            pred = (s_tr >= thr).astype(int)
            tpr = ((pred == 1) & (l_tr == 1)).sum() / max(1, (l_tr == 1).sum())
            tnr = ((pred == 0) & (l_tr == 0)).sum() / max(1, (l_tr == 0).sum())
            acc = 0.5 * (tpr + tnr)
            if acc > best_acc:
                best_acc, best_thr = acc, thr
        pred = (s_te >= best_thr).astype(int)
        tpr = ((pred == 1) & (l_te == 1)).sum() / max(1, (l_te == 1).sum())
        tnr = ((pred == 0) & (l_te == 0)).sum() / max(1, (l_te == 0).sum())
        accs.append(0.5 * (tpr + tnr))
    return float(np.mean(accs))


def evaluate(member_like: np.ndarray, labels: np.ndarray,
             eval_mask: np.ndarray) -> dict:
    s, l = member_like[eval_mask], labels[eval_mask]
    return {
        "AUC":   auc_pre_registered(s, l),
        "TPR1":  tpr_at_fpr(s, l, 0.01),
        "TPR01": tpr_at_fpr(s, l, 0.001),
        "ASR":   asr_balanced(s, l),
        "n_eval": int(eval_mask.sum()),
        "n_member": int((l == 1).sum()),
        "n_nm_eval": int((l == 0).sum()),
        "min_calibratable_fpr": float(1.0 / (max(1, (~eval_mask).sum()) + 1)),
    }
