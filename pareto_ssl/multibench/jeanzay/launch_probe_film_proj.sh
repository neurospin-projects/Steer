#!/bin/bash
# Probe the film_mode=proj runs from launch_film_proj.sh
# Usage: bash launch_probe_film_proj.sh <dataset> <approach> <seed>
set -e

DATASET="${1:-humor}"
APPROACH="${2:-2}"
SEED="${3:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/probe_template.slurm"

_submit() {
    local METHOD=$1 FILM=$2 TAG=$3 MODE=$4
    local TMP=$(mktemp /tmp/probe_proj_XXXXXX.slurm)
    sed -e "s/XX_APPROACH/${APPROACH}/g" \
        -e "s/XX_METHOD/${METHOD}/g" \
        -e "s/XX_DATASET/${DATASET}/g" \
        -e "s/XX_SEED/${SEED}/g" \
        -e "s/XX_MODE/${MODE}/g" \
        -e "s/XX_MODALITY/both/g" \
        -e "s/XX_FILM/${FILM}/g" \
        -e "s/XX_TAG/${TAG}/g" \
        -e "s/XX_ENC_SOURCE_APPROACH/${APPROACH}/g" \
        "$TEMPLATE" > "$TMP"
    sbatch "$TMP"
    rm "$TMP"
}

for MODE in validation fewshot; do
    _submit simclr_single_per_batch proj base $MODE
done
