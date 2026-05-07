# Calibration set (NM_aux) protocol

`RestoreRank` is reference-free and label-free; it needs nothing besides
the eval pool. **`RestoreTail`** relaxes this in exactly one direction —
the attacker is also given a small set of **non-member auxiliary**
images `NM_aux` drawn from the same distribution as the training data.
Everything else stays the same: black-box queries, no member labels (not
even on `NM_aux`), no shadow models, no model retraining. This is the
standard non-member-calibrated threat model used by LiRA, RMIA, and
QR-MIA.

## How `NM_aux` is sampled

We carve `NM_aux` out of the **non-member half** of each dataset
(member-side training data is never touched at calibration time). For
every dataset we do exactly the same thing:

1. Take the non-member ID list (e.g. `lol_v1_nonmember.txt`, 250 IDs).
2. Sort it lexicographically / numerically (matching the convention used
   to generate the original split).
3. `np.random.seed(42); perm = np.random.permutation(N_nm)`.
4. The first `round(0.30 * N_nm)` IDs go to **NM_aux** (calibration
   only); the remaining `N_nm - round(0.30 * N_nm)` IDs become
   **NM_eval** (held back for the actual MIA evaluation).

For the LOL v1 example: `N_nm = 250 → |NM_aux| = 75`, `|NM_eval| = 175`.

`mia/calibration.py` does steps 2-4 deterministically; the seed and
ratio are constants in the file so reviewers can audit them with a
single grep.

## Eval pool

The unlabelled pool the attack sees is

    E = M ∪ NM_eval        (members + held-out non-members)

`NM_aux` is **not** in `E`. All AUC / TPR / ASR numbers are computed on
`E`, never on `NM_aux`. This is the strict v5 protocol — using
`NM_aux` images at evaluation time would inflate every score by leaking
"known non-members" into the negative class.

## Direction convention

For RestoreTail (and every score that is calibrated against `NM_aux`)
we report **pre-registered** AUC, i.e. we do *not* take
`max(AUC, 1-AUC)`. The direction of every component score is fixed in
code ("higher → more member-like") before looking at any membership
labels, and the AUC is reported as-is. This is stricter than what we use
for RestoreRank (where the within-batch rank ensemble is symmetric and
direction-flipping is harmless), and it is the convention used by the
original QR-MIA / LiRA benchmark protocols.

## Lower bound on FPR resolution

The smallest meaningful FPR an `NM_aux`-calibrated method can resolve
is `1 / (|NM_aux| + 1)`. For LOL v1 that is `1 / 76 ≈ 1.3 %`, so
TPR @ 0.1 % FPR is **not** a meaningful audit metric on small-`NM_aux`
datasets and should be read with caution. We follow the original
QR-MIA paper in falling back to TPR @ 1 % FPR when `|NM_aux| < 100`.
