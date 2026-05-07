"""Unified runner: compute every reference-free baseline on every image.

Iterates over `member/` and `nonmember/`, loads each (low, high, restored)
triplet once, then asks every registered baseline to produce its columns.
The result is a single CSV with one row per image and one column per
baseline score:

    out_root/scores/baselines.csv
        image_id, split, label, l1, l2, psnr, ssim, lpips,
        deg_clean_psnr, rg_psnr,
        mink_pixel_low10, mink_pixel_low20, mink_pixel_low50,
        freq_band_low, freq_band_mid, freq_band_high,
        selfsim_mse_neg, selfsim_topk_overlap, selfsim_diag_corr,
        edge_coherence_sobel_iou, edge_coherence_grad_cosine,
        gmsd_neg,
        degrade_restore_cos

20 score columns total. Optional-dep baselines (`lpips`,
`degrade_restore_cos`) write NaN if their dependency is missing.

Usage:
    python -m mia.compute_baselines \
        --split_root    /path/to/lol_split \
        --restored_root /path/to/exp_root/results \
        --out_root      /path/to/exp_root \
        [--baselines all|name1,name2,...] \
        [--device cuda|cpu]

Run `python -m mia.compute_baselines --list` to print every registered
baseline.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

# allow `python mia/compute_baselines.py` from the repo root
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from mia.baselines import REGISTRY, ALL_COLUMNS         # noqa: E402
from mia.baselines._image import load_float01           # noqa: E402
from mia.baselines._registry import BaselineCtx         # noqa: E402


def select(names: str) -> list[str]:
    if names == "all":
        return list(REGISTRY.keys())
    out = []
    for n in (s.strip() for s in names.split(",") if s.strip()):
        if n not in REGISTRY:
            raise SystemExit(f"unknown baseline {n!r}; known: {sorted(REGISTRY)}")
        out.append(n)
    return out


def iter_triplets(split_root: Path, restored_root: Path):
    for split, label in (("member", 1), ("nonmember", 0)):
        low_d = split_root / split / "low"
        high_d = split_root / split / "high"
        rest_d = restored_root / split / "restored"
        if not (low_d.is_dir() and high_d.is_dir() and rest_d.is_dir()):
            raise SystemExit(
                f"missing one of: {low_d}, {high_d}, {rest_d}"
            )
        for low_p in sorted(low_d.glob("*.png")):
            iid = low_p.stem
            high_p = high_d / f"{iid}.png"
            rest_p = rest_d / f"{iid}.png"
            if not (high_p.exists() and rest_p.exists()):
                continue
            yield iid, split, label, low_p, high_p, rest_p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_root", type=Path)
    ap.add_argument("--restored_root", type=Path)
    ap.add_argument("--out_root", type=Path)
    ap.add_argument("--baselines", default="all",
                    help="'all' or comma-separated list of registered names")
    ap.add_argument("--device", default="cpu",
                    help="cpu or cuda; only the LPIPS / CLIP baselines use this")
    ap.add_argument("--list", action="store_true",
                    help="print every registered baseline and exit")
    args = ap.parse_args(argv)

    if args.list:
        print(f"{'name':22s}  columns")
        print("-" * 70)
        for n, spec in REGISTRY.items():
            extra = f"  (optional dep: {spec.optional_dep})" if spec.optional_dep else ""
            print(f"  {n:20s}  {', '.join(spec.columns)}{extra}")
        return 0

    for required in ("split_root", "restored_root", "out_root"):
        if getattr(args, required) is None:
            ap.error(f"--{required} is required (unless --list is given)")

    enabled = select(args.baselines)
    cols_all = []
    for n in enabled:
        for c in REGISTRY[n].columns:
            if c not in cols_all:
                cols_all.append(c)

    out_csv = args.out_root / "scores" / "baselines.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    n_images = 0
    for iid, split, label, low_p, high_p, rest_p in iter_triplets(
        args.split_root, args.restored_root,
    ):
        low = load_float01(low_p)
        high = load_float01(high_p)
        rest = load_float01(rest_p)
        ctx = BaselineCtx(image_id=iid, device=args.device, cache={})
        row = {"image_id": iid, "split": split, "label": label}
        for n in enabled:
            try:
                row.update(REGISTRY[n].compute(low, high, rest, ctx))
            except Exception as e:                                       # noqa: BLE001
                for c in REGISTRY[n].columns:
                    row[c] = float("nan")
                if n_images < 3:
                    print(f"  [{iid}] {n}: {type(e).__name__}: {e}")
        rows.append(row)
        n_images += 1
        if n_images % 50 == 0:
            print(f"  {n_images} images  {n_images / (time.time() - t0):.1f} img/s")

    fieldnames = ["image_id", "split", "label", *cols_all]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"\nwrote {len(rows)} rows × {len(cols_all)} score columns -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
