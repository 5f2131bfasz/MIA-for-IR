"""Materialise member / non-member directories for the LOL v1 example.

Reads `data_split/lol_v1_member.txt` + `data_split/lol_v1_nonmember.txt` and
copies (or symlinks) the matching `low/` and `high/` PNGs from the original
LOL v1 distribution into the layout expected by the rest of the pipeline:

    out_root/
    ├── member/
    │   ├── low/   (250 PNGs)
    │   └── high/  (250 PNGs)
    └── nonmember/
        ├── low/   (250 PNGs)
        └── high/  (250 PNGs)

The target model is trained on `member/` only; both halves are used at
attack time.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def find_pair(lol_root: Path, image_id: int) -> tuple[Path, Path]:
    """Locate (low, high) for a LOL v1 image_id; ID may live in our485 or eval15."""
    for sub in ("our485", "eval15"):
        low = lol_root / sub / "low" / f"{image_id}.png"
        high = lol_root / sub / "high" / f"{image_id}.png"
        if low.exists() and high.exists():
            return low, high
    raise FileNotFoundError(f"LOL v1 image {image_id} not found under {lol_root}.")


def materialise(split_name: str, ids: list[int], lol_root: Path,
                out_root: Path, mode: str) -> None:
    low_dir = out_root / split_name / "low"
    high_dir = out_root / split_name / "high"
    low_dir.mkdir(parents=True, exist_ok=True)
    high_dir.mkdir(parents=True, exist_ok=True)
    for iid in ids:
        low_src, high_src = find_pair(lol_root, iid)
        low_dst = low_dir / f"{iid}.png"
        high_dst = high_dir / f"{iid}.png"
        for src, dst in ((low_src, low_dst), (high_src, high_dst)):
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if mode == "symlink":
                dst.symlink_to(src.resolve())
            else:
                shutil.copy2(src, dst)
    print(f"  {split_name}: {len(ids)} pairs -> {out_root / split_name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lol_root", type=Path, required=True,
                    help="Path to LOLdataset/ (containing our485/ and eval15/).")
    ap.add_argument("--out_root", type=Path, required=True,
                    help="Destination root (will create member/ and nonmember/ inside).")
    ap.add_argument("--split_dir", type=Path,
                    default=Path(__file__).resolve().parent / "data_split")
    ap.add_argument("--mode", choices=("symlink", "copy"), default="symlink",
                    help="symlink (default) avoids duplicating ~30 MB of PNGs.")
    args = ap.parse_args()

    member = [int(x) for x in (args.split_dir / "lol_v1_member.txt").read_text().split()]
    nonmember = [int(x) for x in (args.split_dir / "lol_v1_nonmember.txt").read_text().split()]
    print(f"member={len(member)}, nonmember={len(nonmember)}, mode={args.mode}")

    materialise("member", member, args.lol_root, args.out_root, args.mode)
    materialise("nonmember", nonmember, args.lol_root, args.out_root, args.mode)
    print("Done.")
