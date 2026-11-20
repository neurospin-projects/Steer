#!/bin/bash
# Train best configs on MUsTARD dataset.
# Mirrors the winning configs from HUMOR + MOSI:
#   SimCLR  film=none/full base
#   FactorCL film=none/token/full wv2_hlr5
#
# Usage: bash launch_mustard.sh <approach> <seed>
# Example: bash launch_mustard.sh 2 42
set -e

DATASET="mustard"
APPROACH="${1:-2}"
SEED="${2:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/template.slurm"
TIME="04:00:00"

_submit() {
    local METHOD="$1" FILM="$2" LAM_DIST="$3" HLR="$4" TAG="$5"
    local OUT_NAME="${METHOD}_film${FILM}_${TAG}_seed${SEED}"
    local TMP=$(mktemp /tmp/slurm_mustard_XXXXXX.slurm)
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

_submit simclr_single_per_batch none  uniform   1.0 base
_submit simclr_single_per_batch full  uniform   1.0 base
_submit factorcl_warmup         none  warmup_v2 5.0 wv2_hlr5
_submit factorcl_warmup         token warmup_v2 5.0 wv2_hlr5
_submit factorcl_warmup         full  warmup_v2 5.0 wv2_hlr5
