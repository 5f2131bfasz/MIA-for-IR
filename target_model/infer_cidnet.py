"""Run CIDNet inference on member ∪ non-member.

Loads the upstream HVI-CIDNet model and writes restored PNGs to

    out_root/{member,nonmember}/restored/{image_id}.png

The script is intentionally a thin wrapper: we import CIDNet's `CIDNet` class
from the upstream repo, mirroring the inference path in
`HVI-CIDNet/predict.py`. If the upstream layout changes, point `--cidnet_repo`
at your local clone and adjust the import line below.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_image(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def save_image(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    arr = (arr * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def build_cidnet(cidnet_repo: Path, ckpt: Path, device: str) -> torch.nn.Module:
    sys.path.insert(0, str(cidnet_repo))
    from net.CIDNet import CIDNet  # noqa: E402  (provided by upstream repo)

    model = CIDNet().to(device)
    state = torch.load(str(ckpt), map_location=device)
    if isinstance(state, dict) and "params" in state:
        state = state["params"]
    model.load_state_dict(state, strict=True)
    model.eval()
    if hasattr(model, "trans"):
        model.trans.gated = True   # CIDNet's gated colour transform at inference
    return model


@torch.no_grad()
def restore_split(model: torch.nn.Module, low_dir: Path, out_dir: Path,
                  device: str) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in sorted(low_dir.glob("*.png")):
        x = load_image(src).to(device)
        y = model(x)
        if isinstance(y, (tuple, list)):
            y = y[0]
        save_image(y.detach(), out_dir / src.name)
        n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cidnet_repo", type=Path, required=True,
                    help="Path to the cloned HVI-CIDNet repo.")
    ap.add_argument("--ckpt", type=Path, required=True,
                    help="final.pth produced by member-only training.")
    ap.add_argument("--split_root", type=Path, required=True,
                    help="Output of prepare_data.py (contains member/ and nonmember/).")
    ap.add_argument("--out_root", type=Path, required=True,
                    help="Destination root for restored PNGs.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = build_cidnet(args.cidnet_repo, args.ckpt, args.device)
    print(f"loaded CIDNet @ {args.ckpt} on {args.device}")

    for split in ("member", "nonmember"):
        low_dir = args.split_root / split / "low"
        out_dir = args.out_root / split / "restored"
        n = restore_split(model, low_dir, out_dir, args.device)
        print(f"  {split}: {n} restored -> {out_dir}")
    print("Done.")
