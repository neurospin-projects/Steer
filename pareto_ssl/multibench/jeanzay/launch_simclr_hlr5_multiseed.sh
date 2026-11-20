#!/bin/bash
# Train approach 2 SimCLR hlr5 (fully separate 4-head, head_lr_mult=5) — exactly 15 jobs.
# 5 seeds × 3 datasets (mosi, humor, mustard). film=none, lam_dist=uniform.
#
# Usage: bash launch_simclr_hlr5_multiseed.sh [--seeds "42 43 44 45 46"] [--dataset all|mosi|humor|mustard]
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
TEMPLATE="$SCRIPT_DIR/template.slurm"

DATASETS="$DATASET"
[ "$DATASET" = "all" ] && DATASETS="mosi humor mustard"

echo "=== SimCLR hlr5 (approach 2, film=none) training: seeds=$SEEDS datasets=$DATASETS ==="

for DS in $DATASETS; do
    for SEED in $SEEDS; do
        OUT_NAME="simclr_single_per_batch_filmnone_hlr5_seed${SEED}"
        TMP=$(mktemp /tmp/slurm_simclr_hlr5_XXXXXX.slurm)
        sed -e "s/XX_DATASET/$DS/g" \
            -e "s/XX_APPROACH/2/g" \
            -e "s/XX_METHOD/simclr_single_per_batch/g" \
            -e "s/XX_LAM_DIST/uniform/g" \
            -e "s/XX_SEED/$SEED/g" \
            -e "s/XX_FILM/none/g" \
            -e "s/XX_TAG/hlr5/g" \
            -e "s/XX_HEAD_LR_MULT/5.0/g" \
            -e "s/XX_LORA_BRANCHES/3/g" \
            -e "s/XX_LORA_LR_MULT_T/1.0/g" \
            -e "s/XX_LORA_LAYERS/3/g" \
            -e "s/XX_VAR_REG_WEIGHT/0.0/g" \
            -e "s/XX_CURVE_REG_WEIGHT/0.0/g" \
            -e "s/XX_ORTH_REG_WEIGHT/0.0/g" \
            -e "s/XX_PROJ_PRENORM//g" \
            -e "s/XX_WARMUP_EPOCHS/0/g" \
            -e "s/XX_LR/3e-4/g" \
            -e "s/XX_WD/1e-4/g" \
            -e "s/XX_ARCH/factorcl_based/g" \
            -e "s/XX_OUT_NAME/$OUT_NAME/g" \
            -e "s/XX_TIME/08:00:00/g" \
            "$TEMPLATE" > "$TMP"
        sbatch "$TMP"
        rm "$TMP"
        echo "  Submitted $DS seed=$SEED → $OUT_NAME"
    done
done

echo "=== Done. $(echo $DATASETS | wc -w) datasets × $(echo $SEEDS | wc -w) seeds = $(( $(echo $DATASETS | wc -w) * $(echo $SEEDS | wc -w) )) jobs. ==="
