#!/bin/bash
# Probe approach 2 SimCLR hlr5 with validation_cv — exactly 15 jobs.
# 5 seeds × 3 datasets. Uses inference-time interpolation z(λ)=normalize(λ*z_r+(1-λ)*z_u).
#
# Usage: bash launch_probe_simclr_hlr5_multiseed.sh [--seeds "42 43 44 45 46"] [--dataset all|mosi|humor|mustard]
set -e

SEEDS="42 43 44 45 46"
DATASET="all"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seeds)   SEEDS="$2";   shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/probe_template.slurm"

DATASETS="$DATASET"
[ "$DATASET" = "all" ] && DATASETS="mosi humor mustard"

echo "=== SimCLR hlr5 (approach 2) probing validation_cv: seeds=$SEEDS datasets=$DATASETS ==="

for DS in $DATASETS; do
    for SEED in $SEEDS; do
        TMP=$(mktemp /tmp/probe_simclr_hlr5_XXXXXX.slurm)
        sed -e "s/XX_DATASET/$DS/g" \
            -e "s/XX_APPROACH/2/g" \
            -e "s/XX_METHOD/simclr_single_per_batch/g" \
            -e "s/XX_SEED/$SEED/g" \
            -e "s/XX_MODE/validation_cv/g" \
            -e "s/XX_FILM/none/g" \
            -e "s/XX_TAG/hlr5/g" \
            -e "s/XX_LORA_TAG//g" \
            -e "s/XX_MODALITY/both/g" \
            -e "s/XX_ENC_SOURCE_APPROACH/2/g" \
            -e "s/XX_ARCH_SUFFIX//g" \
            -e "s/XX_LL_SUFFIX//g" \
            "$TEMPLATE" > "$TMP"
        sbatch "$TMP"
        rm "$TMP"
        echo "  Submitted probe $DS seed=$SEED → validation_cv"
    done
done

echo "=== Done. $(echo $DATASETS | wc -w) datasets × $(echo $SEEDS | wc -w) seeds = $(( $(echo $DATASETS | wc -w) * $(echo $SEEDS | wc -w) )) jobs. ==="
