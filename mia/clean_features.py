"""Hand-crafted features of the clean (GT) image.

These five scalar features are the inputs to the Bagged-QR backbone of
RestoreTail (Tang 2023 NeurIPS spirit): the calibrator learns the
mapping `clean_features → expected_L1_loss` purely from NM_aux, so the
features must capture *image difficulty* without leaking anything about
the model. We use only the GT image — no degraded image, no model
output — to keep the calibrator independent of the target model.

Output: `out_root/scores/clean_features.csv`
Columns: image_id, split, label, clean_brightness, clean_dark_channel,
         clean_edge_density, clean_freq_entropy, clean_texture

All five are pure NumPy (no OpenCV / no torch) and run in well under a
minute on the LOL v1 example.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


# ----------------------------------------------------------------------
# Per-image features
# ----------------------------------------------------------------------

def _load_rgb01(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _to_gray(img: np.ndarray) -> np.ndarray:
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)


def _sobel(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(g, 1, mode="edge")
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 2.0
    gx += p[:-2, 2:] - p[:-2, :-2] + p[2:, 2:] - p[2:, :-2]
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 2.0
    gy += p[2:, :-2] - p[:-2, :-2] + p[2:, 2:] - p[:-2, 2:]
    return gx.astype(np.float32), gy.astype(np.float32)


def edge_density(g: np.ndarray) -> float:
    gx, gy = _sobel(g)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def texture_complexity(g: np.ndarray) -> float:
    """Variance of the discrete Laplacian — Pech-Pacheco texture score."""
    p = np.pad(g, 1, mode="edge")
    lap = (4.0 * p[1:-1, 1:-1]
           - p[:-2, 1:-1] - p[2:, 1:-1]
           - p[1:-1, :-2] - p[1:-1, 2:])
    return float(lap[1:-1, 1:-1].var())


def freq_entropy(g: np.ndarray, n_rings: int = 10) -> float:
    """Shannon entropy of the radial-ring energy distribution of |FFT|²."""
    h, w = g.shape
    P = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    R = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    bins = np.linspace(0, float(R.max()), n_rings + 1)
    e = np.array([P[(R >= bins[i]) & (R < bins[i + 1])].sum() for i in range(n_rings)],
                 dtype=np.float64)
    e = e / (e.sum() + 1e-12) + 1e-12
    return float(-(e * np.log(e)).sum())


def dark_channel_mean(rgb: np.ndarray) -> float:
    return float(rgb.min(axis=2).mean())


def per_image(gt_path: Path) -> dict[str, float]:
    rgb = _load_rgb01(gt_path)
    g = _to_gray(rgb)
    return {
        "clean_brightness":   float(g.mean()),
        "clean_dark_channel": dark_channel_mean(rgb),
        "clean_edge_density": edge_density(g),
        "clean_freq_entropy": freq_entropy(g),
        "clean_texture":      texture_complexity(g),
    }


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

COLUMNS = ["clean_brightness", "clean_dark_channel", "clean_edge_density",
           "clean_freq_entropy", "clean_texture"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_root", type=Path, required=True,
                    help="Output of prepare_data.py (member/, nonmember/).")
    ap.add_argument("--out_root", type=Path, required=True)
    args = ap.parse_args()

    out_csv = args.out_root / "scores" / "clean_features.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, label in (("member", 1), ("nonmember", 0)):
        gt_dir = args.split_root / split / "high"
        if not gt_dir.is_dir():
            raise SystemExit(f"missing {gt_dir}")
        for p in sorted(gt_dir.glob("*.png")):
            row = {"image_id": p.stem, "split": split, "label": label}
            row.update(per_image(p))
            rows.append(row)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "split", "label", *COLUMNS])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows × {len(COLUMNS)} features -> {out_csv}")


if __name__ == "__main__":
    main()
