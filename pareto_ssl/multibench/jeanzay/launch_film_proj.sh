#!/bin/bash
# SimCLR + film_mode=proj on Jean-Zay — follows same pattern as launch_film_fixed.sh
#
# Usage: bash launch_film_proj.sh <dataset> <approach> <seed>
# Example: bash launch_film_proj.sh mosi 2 42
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
    local TMP=$(mktemp /tmp/slurm_proj_XXXXXX.slurm)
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

_submit simclr_single_per_batch proj uniform 1.0 base
