#!/bin/bash
# Usage: bash launch_film_ablation.sh <dataset> <approach> <seed>
# Launches 6 jobs: 2 methods × 3 film_modes (none/token/full)
set -e

DATASET="${1:-humor}"
APPROACH="${2:-2}"
SEED="${3:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/template.slurm"

TIME="08:00:00"
if [ "$APPROACH" = "1" ]; then TIME="04:00:00"; fi

_submit() {
    local METHOD="$1"
    local FILM="$2"
    local LAM_DIST="uniform"
    if [ "$METHOD" = "factorcl_warmup" ]; then LAM_DIST="warmup"; fi
    local OUT_NAME="${METHOD}_film${FILM}_seed${SEED}"
    local TMP=$(mktemp /tmp/slurm_film_XXXXXX.slurm)
    sed -e "s/XX_DATASET/$DATASET/g" \
        -e "s/XX_APPROACH/$APPROACH/g" \
        -e "s/XX_METHOD/$METHOD/g" \
        -e "s/XX_LAM_DIST/$LAM_DIST/g" \
        -e "s/XX_SEED/$SEED/g" \
        -e "s/XX_FILM/$FILM/g" \
        -e "s/XX_TAG/base/g" \
        -e "s/XX_HEAD_LR_MULT/1.0/g" \
        -e "s/XX_OUT_NAME/$OUT_NAME/g" \
        -e "s/XX_TIME/$TIME/g" \
        "$TEMPLATE" > "$TMP"
    sbatch "$TMP"
    rm "$TMP"
}

for METHOD in simclr_single_per_batch factorcl_warmup; do
    for FILM in none token full; do
        _submit "$METHOD" "$FILM"
    done
done
