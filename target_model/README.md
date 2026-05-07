# Target model (CIDNet × LOL v1)

We use the upstream **HVI-CIDNet** ([Yan *et al.*, 2024](https://arxiv.org/abs/2402.05809);
GitHub: `Fediory/HVI-CIDNet`) without architectural modifications. The only
changes are:

1. Train on the **member half** of LOL v1 (250 image pairs) instead of the
   official 485 train pairs.
2. Save a checkpoint at the end of training (`final.pth`).
3. Run inference on **all 500 pairs** (member + non-member) and dump the
   restored PNGs to disk.

## 1. Clone CIDNet

```bash
git clone https://github.com/Fediory/HVI-CIDNet.git
cd HVI-CIDNet
pip install -r requirements.txt   # follow the upstream README
```

## 2. Point the loader at our split

Replace the upstream LOL v1 train manifest with our member-only directory:

```bash
# from prepare_data.py:
#   /path/to/lol_split/member/{low,high}      # 250 pairs (target training data)
#   /path/to/lol_split/nonmember/{low,high}   # 250 pairs (held-out, only used at attack time)
```

Edit the upstream config (`HVI-CIDNet/options/LOLv1.yaml` or equivalent;
the file name varies between releases) so the training set is
`/path/to/lol_split/member/`. Keep all other hyper-parameters at their
upstream defaults: 1500 epochs, AdamW with cosine schedule, batch size 8,
HVI colour-space loss weights `lambda_l1=1.0, lambda_p=1.0, lambda_e=1.0`.

## 3. Train

```bash
python train.py --opt options/LOLv1.yaml
```

Total wall-clock on a single A100: ~25 minutes.

Save the final weights as `final.pth` somewhere convenient
(e.g. `runs/cidnet_lolv1_member/final.pth`).

## 4. Inference on member ∪ non-member

Use the supplied wrapper:

```bash
python infer_cidnet.py \
    --cidnet_repo /path/to/HVI-CIDNet \
    --ckpt        /path/to/final.pth \
    --split_root  /path/to/lol_split \
    --out_root    /path/to/exp_root/results
```

This produces:

```
exp_root/results/
├── member/restored/{ID}.png      # 250 restored images
└── nonmember/restored/{ID}.png   # 250 restored images
```

The MIA scripts under `../mia/` consume exactly this directory.

## Reference numbers

Trained for 1500 epochs on the member half, our run reports

| Set        | PSNR   | SSIM  |
|------------|-------:|------:|
| member     | 27.89  | 0.876 |
| non-member | 21.66  | 0.837 |

That ~6 dB PSNR gap is the over-fitting signal RestoreRank exploits.
