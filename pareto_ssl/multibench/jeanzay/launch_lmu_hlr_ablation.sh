#!/bin/bash
# Ablation: warmup schedule (wv2) and head_lr_mult (hlr) — separate for clean comparison.
#
# Ablation 1 — warmup_v2: starts balanced at λ=0.5, free exploration, then extremes.
#              Only applies to factorcl_warmup (simclr always uses uniform).
# Ablation 2 — hlr5: projection heads train at 5× encoder LR.
#
# Runs 4 configs × 2 methods = 8 jobs:
#   base    : original warmup,   hlr=1.0
#   wv2     : warmup_v2,         hlr=1.0  (new schedule only)
#   hlr5    : original warmup,   hlr=5.0  (separate LR only)
#   wv2_hlr5: warmup_v2,         hlr=5.0  (both)
#
# Usage: bash launch_lmu_hlr_ablation.sh <dataset> <approach> <seed>
# Example: bash launch_lmu_hlr_ablation.sh humor 2 42
set -e

DATASET="${1:-humor}"
APPROACH="${2:-2}"
SEED="${3:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/template.slurm"

TIME="08:00:00"
if [ "$APPROACH" = "1" ]; then TIME="04:00:00"; fi

_submit() {
    local METHOD="$1" FILM="$2" LAM_DIST="$3" HLR="$4" TAG="$5"
    local OUT_NAME="${METHOD}_film${FILM}_${TAG}_seed${SEED}"
    local TMP=$(mktemp /tmp/slurm_abl_XXXXXX.slurm)
    sed -e "s/XX_DATASET/$DATASET/g" \
        -e "s/XX_APPROACH/$APPROACH/g" \
        -e "s/XX_METHOD/$METHOD/g" \
        -e "s/XX_LAM_DIST/$LAM_DIST/g" \
        -e "s/XX_SEED/$SEED/g" \
        -e "s/XX_FILM/$FILM/g" \
        -e "s/XX_TAG/$TAG/g" \
        -e "s/XX_HEAD_LR_MULT/$HLR/g" \
        -e "s/XX_OUT_NAME/$OUT_NAME/g" \
        -e "s/XX_TIME/$TIME/g" \
        "$TEMPLATE" > "$TMP"
    sbatch "$TMP"
    rm "$TMP"
}

# simclr always uses uniform (warmup_v2 is factorcl-only)
_submit simclr_single_per_batch none uniform    1.0 base
_submit simclr_single_per_batch none uniform    5.0 hlr5

# factorcl: 4 configs
_submit factorcl_warmup none warmup     1.0 base
_submit factorcl_warmup none warmup_v2  1.0 wv2
_submit factorcl_warmup none warmup     5.0 hlr5
_submit factorcl_warmup none warmup_v2  5.0 wv2_hlr5
