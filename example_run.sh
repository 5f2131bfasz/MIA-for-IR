#!/usr/bin/env bash
# End-to-end CIDNet × LOL v1 pipeline (anonymous release).
# Edit the four LOCAL paths below, then run:  bash example_run.sh
set -euo pipefail

# === Paths to edit =========================================================
LOL_ROOT="/path/to/LOLdataset"            # contains our485/ and eval15/
SPLIT_ROOT="/path/to/lol_split"           # output of prepare_data.py
CIDNET_REPO="/path/to/HVI-CIDNet"         # cloned upstream repo
EXP_ROOT="/path/to/exp_root"              # restored PNGs + CSV outputs
CKPT="/path/to/final.pth"                 # CIDNet trained on member half
# ===========================================================================

cd "$(dirname "$0")"

echo "[1/6] materialise member / non-member splits"
python prepare_data.py --lol_root "$LOL_ROOT" --out_root "$SPLIT_ROOT"

echo "[2/6] CIDNet inference (member ∪ non-member)"
python target_model/infer_cidnet.py \
    --cidnet_repo "$CIDNET_REPO" \
    --ckpt        "$CKPT" \
    --split_root  "$SPLIT_ROOT" \
    --out_root    "$EXP_ROOT/results"

echo "[3/6] compute all 20 baselines (one CSV)"
python -m mia.compute_baselines \
    --split_root    "$SPLIT_ROOT" \
    --restored_root "$EXP_ROOT/results" \
    --out_root      "$EXP_ROOT" \
    --device        cuda

echo "[4/6] RestoreRank (P1) — reference-free, label-free"
python -m mia.restore_rank --out_root "$EXP_ROOT"

echo "[5/6] clean image features (input to RestoreTail's QR backbone)"
python -m mia.clean_features \
    --split_root "$SPLIT_ROOT" \
    --out_root   "$EXP_ROOT"

echo "[6/6] RestoreTail (P2) — non-member-calibrated extension of P1"
python -m mia.restore_tail \
    --out_root        "$EXP_ROOT" \
    --nm_aux_ids_file data_split/lol_v1_nm_aux.txt
