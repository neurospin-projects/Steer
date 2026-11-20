#!/bin/bash
# Launch validation_cv probes for the λ* gate experiment.
# Uses k-fold CV on the full valid set instead of a single 80/20 split.
# Run this for fix3 (and optionally fix6/fix7) across all seeds and datasets.
#
# Usage: bash launch_probe_cv.sh [--seeds "42 43 44 45 46"] [--dataset all|mosi|humor|mustard] [--fix fix3]
set -e

SEEDS="42 43 44 45 46"
DATASET="all"
FIX="fix3"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seeds)   SEEDS="$2";   shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --fix)     FIX="$2";     shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Launching validation_cv probes: fix=$FIX seeds=$SEEDS dataset=$DATASET ==="

for SEED in $SEEDS; do
    echo "--- Seed $SEED ---"
    bash "$SCRIPT_DIR/launch_probe_film_fixed.sh" --dataset "$DATASET" --approach 4 --method simclr --film proj --branches curve --fix "$FIX" --seed "$SEED" --mode validation_cv
done

echo "=== Done. ==="
