#!/bin/bash
# Launch all LoRA-curve ablations in one shot for a given dataset and seed.
#
# Ablations submitted:
#   nofix    — base curve (no fix, var_reg=0, warmup=0)
#   fix3     — warmup only (30 endpoint epochs then curve, var_reg=0)
#   fix1soft — soft variance reg only (var_reg=0.1, no warmup)
#
# Usage: bash launch_curve_ablations.sh <dataset> <seed>
#
# Examples:
#   bash launch_curve_ablations.sh mosi 42
#   bash launch_curve_ablations.sh humor 42
#   bash launch_curve_ablations.sh all 42

set -e

DATASET="${1:-mosi}"
SEED="${2:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LAUNCH="$SCRIPT_DIR/launch_film_fixed.sh"

DATASETS="$DATASET"
[ "$DATASET" = "all" ] && DATASETS="mosi humor mustard"

for DS in $DATASETS; do
    echo "=== Submitting curve ablations for $DS seed=$SEED ==="
    bash "$LAUNCH" "$DS" 4 "$SEED" simclr proj curve nofix
    bash "$LAUNCH" "$DS" 4 "$SEED" simclr proj curve fix3
    bash "$LAUNCH" "$DS" 4 "$SEED" simclr proj curve fix1soft
    echo ""
done
