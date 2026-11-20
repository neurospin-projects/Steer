#!/bin/bash
# Probe all LoRA-curve ablations (nofix, fix3, fix1soft) in one shot.
#
# Usage: bash launch_probe_curve_ablations.sh <dataset> <seed>
#
# Examples:
#   bash launch_probe_curve_ablations.sh mosi 42
#   bash launch_probe_curve_ablations.sh all 42

set -e

DATASET="${1:-mosi}"
SEED="${2:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROBE="$SCRIPT_DIR/launch_probe_film_fixed.sh"

DATASETS="$DATASET"
[ "$DATASET" = "all" ] && DATASETS="mosi humor mustard"

for DS in $DATASETS; do
    echo "=== Probing curve ablations for $DS seed=$SEED ==="
    bash "$PROBE" "$DS" 4 "$SEED" simclr proj validation curve nofix
    bash "$PROBE" "$DS" 4 "$SEED" simclr proj validation curve fix3
    bash "$PROBE" "$DS" 4 "$SEED" simclr proj validation curve fix1soft
    echo ""
done
