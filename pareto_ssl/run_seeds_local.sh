#!/bin/bash
# Run all methods across 5 seeds sequentially — meant to run overnight locally.
# Launch from the Program directory:
#   bash pareto_ssl/run_seeds_local.sh

set -e
PROGRAM_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$PROGRAM_DIR/CoMM/data/trifeatures_corr00"
OUT_BASE="$PROGRAM_DIR/pareto_ssl/results_seeds"
LOG_DIR="$OUT_BASE/logs"
mkdir -p "$LOG_DIR"

SEEDS=(42 1 2 3 4)

echo "Starting multi-seed run — $(date)"
echo "Program dir : $PROGRAM_DIR"
echo "Out base    : $OUT_BASE"
echo ""

cd "$PROGRAM_DIR"

for SEED in "${SEEDS[@]}"; do
    OUT_DIR="$OUT_BASE/seed_${SEED}"
    LOG="$LOG_DIR/seed_${SEED}.log"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  Seed $SEED — started $(date)"
    echo "  Log: $LOG"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    python pareto_ssl/benchmark.py \
        --data_dir "$DATA_DIR" \
        --out_dir  "$OUT_DIR" \
        --seed     "$SEED" \
        --epochs   100 \
        --device   cuda \
        --probe_shots 1 \
        2>&1 | tee "$LOG"
    echo "  Seed $SEED done — $(date)"
    echo ""
done

echo "All seeds complete — $(date)"
echo ""
echo "Now run:"
echo "  python pareto_ssl/aggregate_seeds.py --seeds_dir pareto_ssl/results_seeds"
