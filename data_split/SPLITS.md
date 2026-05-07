# Dataset splits

Deterministic member / non-member splits for every dataset used in the
benchmark. The same algorithm is applied everywhere; only the unit of
splitting changes (image, scene, GT-with-paired-corruptions, patch).

This file documents the convention so reviewers can reproduce any split
bit-for-bit. The repo only ships the LOL v1 ID lists (`lol_v1_*.txt`);
running `python make_split.py --lol_root ...` regenerates them. Other
datasets follow the recipe below — generating each list is a 5-line
script if you have the source data on disk.

---

## Per-dataset specifications

| # | Dataset      | Task            | Split unit           | N (units) | Member | Non-member | Dropped | Total images per side |
|---|--------------|-----------------|----------------------|----------:|-------:|-----------:|---------|---------------------:|
| 1 | LOL v1       | low-light       | image pair           | 500       | 250    | 250        | —       | 250                  |
| 2 | LOL v2 Real  | low-light       | image pair           | 789       | 394    | 394        | `00103` | 394                  |
| 3 | DDN-Data     | deraining       | clean GT (×14 rainy) | 1 000     | 500    | 500        | —       | 7 000                |
| 4 | RealRain-1K  | deraining       | image pair           | 1 120     | 560    | 560        | —       | 560                  |
| 5 | ITS          | dehazing        | clean GT (×10 hazy)  | 1 399     | 699    | 699        | `1127`  | 6 990                |
| 6 | LMHaze       | dehazing        | scene (3-digit prefix) | 611     | 305    | 305        | `258` (+ 1 swap) | 2 519       |
| 7 | Flickr2K     | super-resolution | HR image            | 2 650     | 1 325  | 1 325      | —       | 1 325                |
| 8 | DRealSR x4   | super-resolution | source scene + per-scene patch balance | 841 (scenes) | 424 sc / 15 182 pa | 417 sc / 15 182 pa | 138 patches | 15 182 |
| 9 | BSD400       | denoising        | clean image         | 400       | 200    | 200        | —       | 200 (noise added on the fly) |
| 10 | SIDD-Medium | denoising        | scene instance + per-image patch sampling | 160 (scenes) | 80 sc / 1 280 pa | 80 sc / 1 280 pa | — | 1 280 |

Sanity numbers (`perm[0], perm[1], perm[2]` after `np.random.seed(42); np.random.permutation(N)`):

| Dataset | N | perm[0] | perm[1] | perm[2] |
|---|---:|---:|---:|---:|
| LOL v1 | 500 | 361 | 73 | 374 |
| LOL v2 Real | 789 | 511 | 39 | 211 |
| DDN-Data | 1 000 | 521 | 737 | 740 |
| RealRain-1K | 1 120 | 243 | 101 | 963 |
| ITS | 1 399 | 665 | 624 | 115 |
| Flickr2K | 2 650 | 299 | 1 563 | 1 003 |
| BSD400 | 400 | 209 | 280 | 33 |
| SIDD-Medium | 160 | 105 | 108 | 141 |

---

### 1. LOL v1 — low-light enhancement

Merge `LOLdataset/our485/{low,high}` and `LOLdataset/eval15/{low,high}`
into one pool of 500 image pairs (same source distribution; the official
485/15 train/test split is treated as one pool here). Apply the common
algorithm to the 500 IDs.

```python
ids = sorted({int(p.stem) for p in (root/"our485/low").glob("*.png")}
             | {int(p.stem) for p in (root/"eval15/low").glob("*.png")})
member, nonmember = split(ids)        # 250 / 250
```

### 2. LOL v2 Real

Merge `LOLdataset-v2/Real_captured/Train/{Low,Normal}` and
`Test/{Low,Normal}` (789 pairs, IDs `00001`–`00789`). Algorithm gives
394 / 395; the odd extra ID is the deterministic `perm[788] = "00103"` —
**drop it** to get a symmetric 394 / 394 split. Member set is unchanged
from the naive 394 / 395 partition.

### 3. DDN-Data — deraining (primary)

Each clean GT has 14 rainy variants (different rain streak parameters).
Merge `DDN-Data/train` (900 GT × 14 = 12 600) and `test` (100 GT × 14 =
1 400) and split at the **GT-ID** level (1 000 IDs → 500 / 500). All 14
rainy variants of one GT stay on the same side ⇒ 7 000 rainy images per
side.

> Per-pair filename mapping: `train/{input,target}/{pair_id}.jpg` with
> `pair_id = (gt_id - 1) * 14 + variant` for `gt_id ∈ [1, 900]`;
> `test/.../{pair_id}.jpg` with `pair_id = (gt_id - 901) * 14 + variant`
> for `gt_id ∈ [901, 1000]` (test indexing restarts at 1).

### 4. RealRain-1K — deraining (secondary)

Merge `RealRain-1K/{train,test,validation}` (784 + 224 + 112 = 1 120
pairs). The original `train/test/val` split has a slight input-mean
distributional shift; merging removes it. Apply the common algorithm to
the 1 120 integer IDs (1–1120). Yields 560 / 560 image pairs per side.

### 5. ITS — dehazing (primary)

Each clean GT has 10 hazy variants. Apply the algorithm to the 1 399 GT
IDs → 699 / 700. The odd extra ID is `perm[1398] = 1127`; **drop it**.
699 / 699 GTs ⇒ 6 990 hazy images per side. Member set is unchanged from
the 699 / 700 partition.

### 6. LMHaze — dehazing (secondary)

Scene IDs are the 3-digit prefix of the filename `_G5I<4-digit>.png`;
each scene has 1–10 images. 611 scenes total, of which 16 are
`{2-image scenes}`. To equalise both *scene count* and *image count*:

1. **Drop one 2-image scene**: from the 16 candidates pick `pool[np.random.randint(16)]`
   under `seed=42` → drops scene `258` (2 images).
2. **Greedy assign** the remaining 610 scenes after `random.Random(42).shuffle`,
   smaller-side-first (`mc <= nc`).
3. **Symmetric swap** to balance image counts: in `sorted(member) ×
   sorted(nonmember)` find the first pair `(m, n)` with
   `size(m) - size(n) == (mc - nc) // 2`. For seed=42 this is
   `m = "005"` (6 images) ↔ `n = "031"` (3 images); swap them.

Final: 305 / 305 scenes, 2 519 / 2 519 images, dropped scene `258`.
Reproduction script in the comment header of `make_split.py` (or see the
appendix of the paper).

### 7. Flickr2K — super-resolution (primary)

Use the 2 650 HR files in `DF2K/DF2K_train_HR/` (filenames
`000001.png`–`002650.png`); LR follows automatically from
`DF2K_train_LR_bicubic/X4/{stem}x4.png`. Apply the algorithm to the 2 650
HR filenames → 1 325 / 1 325.

### 8. DRealSR x4 — super-resolution (secondary)

Train_x4 contains 30 502 patches drawn from 841 source scenes (1–54
patches each). Naive patch-level shuffle leaks across member /
non-member through shared scenes. We split at the **scene** level, then
balance patch counts within each of 6 camera buckets:

1. **Group** patches by source scene (filename prefix before `_x4_*`).
2. **Bucket** scenes by camera prefix (6 buckets:
   `Canon`, `IMG`, `DSC`, `panasonic`, `P######`, `sony`).
3. **Per-bucket greedy** scene assignment (smaller-side-first) under
   `seed=42`.
4. **Per-bucket patch balancing** — for each bucket take
   `target = min(mem_patches, non_patches)` and use `seed=42` to drop
   the surplus from the larger side.

Final: 424 / 417 scenes, 15 182 / 15 182 patches per side (138 patches
dropped, 0.45 % loss). `Test_x4` (93 full-resolution images) is held out
of MIA entirely.

### 9. BSD400 — denoising (primary)

Files `BSD400/test_001.png` … `test_400.png`. Apply the algorithm to the
400 IDs → 200 / 200. Noise (Gaussian σ ∈ {15, 25, 50}) is added at
training / inference time; no degraded files exist on disk.

### 10. SIDD-Medium — denoising (secondary)

Source data: 160 scene instances × 2 noisy/GT pairs = 320 pairs at
native resolution. We split at the scene level (80 / 80, seed=42), then
crop each image into 8 non-overlapping 256×256 patches at random
positions:

```python
# per-image deterministic seed → 8 patch positions on a (H//256, W//256) grid
per_image_seed = md5(f"42_{scene_id}_{instance_idx}").hexdigest()
```

Both instances per scene are kept ⇒ 80 × 2 × 8 = 1 280 patches per side.

---

## When you add a new dataset

Add one row to the table above and follow the algorithm. If the unit of
splitting is anything other than "one image", be explicit about it
(scene, GT-with-corruptions, patch group) so the split is reproducible
without ambiguity. Whenever `N` is odd, document which ID is dropped.
