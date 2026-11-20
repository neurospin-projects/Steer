#!/bin/bash
# Probe the wv2/hlr ablation runs produced by launch_lmu_hlr_ablation.sh
#
# Usage: bash launch_probe_ablation.sh <dataset> <approach> <seed>
# Example: bash launch_probe_ablation.sh humor 2 42
set -e

DATASET="${1:-humor}"
APPROACH="${2:-2}"
SEED="${3:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/probe_template.slurm"

_submit() {
    local METHOD=$1 FILM=$2 TAG=$3 MODE=$4
    local ENC_SRC=$APPROACH
    [ "$APPROACH" -eq 3 ] && ENC_SRC=2
    local TMP=$(mktemp /tmp/probe_abl_XXXXXX.slurm)
    sed -e "s/XX_APPROACH/${APPROACH}/g" \
        -e "s/XX_METHOD/${METHOD}/g" \
        -e "s/XX_DATASET/${DATASET}/g" \
        -e "s/XX_SEED/${SEED}/g" \
        -e "s/XX_MODE/${MODE}/g" \
        -e "s/XX_MODALITY/both/g" \
        -e "s/XX_FILM/${FILM}/g" \
        -e "s/XX_TAG/${TAG}/g" \
        -e "s/XX_ENC_SOURCE_APPROACH/${ENC_SRC}/g" \
        "$TEMPLATE" > "$TMP"
    sbatch "$TMP"
    rm "$TMP"
}

for MODE in validation fewshot; do
    _submit simclr_single_per_batch none base    $MODE
    _submit simclr_single_per_batch none hlr5    $MODE
    _submit factorcl_warmup         none base    $MODE
    _submit factorcl_warmup         none wv2     $MODE
    _submit factorcl_warmup         none hlr5    $MODE
    _submit factorcl_warmup         none wv2_hlr5 $MODE
done
