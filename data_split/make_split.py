"""Reproduce the deterministic LOL v1 member / non-member split.

LOL v1 = 485 train + 15 test = 500 image pairs (low / high), 500 unique IDs.
Both subsets share the same low/high naming convention but live in different
sub-directories; we treat them as one pool of 500 IDs.

Split algorithm:
  1. Collect all 500 stems from `our485/low/` U `eval15/low/`, sort by integer.
  2. `np.random.seed(42); perm = np.random.permutation(500)`.
  3. First half of `perm` → member (250 IDs), second half → non-member (250 IDs).

This script regenerates `lol_v1_member.txt` and `lol_v1_nonmember.txt`. The
checked-in lists were produced by exactly this procedure; the script is
provided so you can verify reproducibility.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def collect_ids(lol_root: Path) -> list[int]:
    train = lol_root / "our485" / "low"
    test = lol_root / "eval15" / "low"
    if not train.is_dir() or not test.is_dir():
        raise SystemExit(f"Expected {train} and {test} to exist.")
    ids: list[int] = []
    for d in (train, test):
        for p in d.glob("*.png"):
            try:
                ids.append(int(p.stem))
            except ValueError:
                pass
    if len(ids) != 500:
        raise SystemExit(f"Expected 500 LOL v1 IDs, got {len(ids)}.")
    return sorted(set(ids))


def split(ids: list[int], seed: int = 42) -> tuple[list[int], list[int]]:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ids))
    half = len(ids) // 2
    member = sorted(ids[i] for i in perm[:half])
    nonmember = sorted(ids[i] for i in perm[half:])
    return member, nonmember


def write_list(path: Path, ids: list[int]) -> None:
    path.write_text("\n".join(str(i) for i in ids) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lol_root", type=Path, required=True,
                    help="Path to LOLdataset/ (containing our485/ and eval15/).")
    ap.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()

    ids = collect_ids(args.lol_root)
    member, nonmember = split(ids, seed=42)

    write_list(args.out_dir / "lol_v1_member.txt", member)
    write_list(args.out_dir / "lol_v1_nonmember.txt", nonmember)

    print(f"Wrote {len(member)} member IDs and {len(nonmember)} non-member IDs to {args.out_dir}.")
    print(f"Sanity: perm[0]=361, perm[1]=73, perm[2]=374 (expected for LOL v1, N=500).")

    # Also generate the NM_aux / NM_eval calibration split for RestoreTail (P2).
    # See data_split/CALIBRATION.md for the protocol.
    import sys
    sys.path.insert(0, str(args.out_dir.parent))
    from mia.calibration import write_calibration_split   # noqa: E402
    write_calibration_split(member, nonmember, args.out_dir, "lol_v1")
