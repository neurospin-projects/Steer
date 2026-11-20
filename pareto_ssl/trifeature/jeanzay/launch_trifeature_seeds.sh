#!/bin/bash
# Submit trifeature multi-seed runs for the per-task λ claim.
#
# Usage:
#   bash launch_trifeature_seeds.sh                              # simplex + linear, seeds 42-46
#   bash launch_trifeature_seeds.sh simclr_lora_simplex          # one method, seeds 42-46
#   SEEDS="43 44" bash launch_trifeature_seeds.sh simclr_lora_simplex
#
# Each (method, seed) goes to its own _parts/<method>_s<seed> folder, so seeds
# never overwrite each other. Afterwards:
#   python pareto_ssl/trifeature/merge_results.py --out_dir pareto_ssl/results_15shapes_jeanzay
#   python pareto_ssl/trifeature/task_lambda_analysis.py --parts pareto_ssl/results_15shapes_jeanzay/_parts
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SEEDS="${SEEDS:-42 43 44 45 46}"
METHODS="${*:-simclr_lora_simplex simclr_lora_linear}"

for M in $METHODS; do
    for S in $SEEDS; do
        echo "submitting ${M} seed ${S}"
        METHOD="$M" SEED="$S" sbatch -J "tf15_${M}_s${S}" "$SCRIPT_DIR/run_trifeature_seeds.slurm"
    done
done

echo
echo "total: $(echo $METHODS | wc -w) method(s) x $(echo $SEEDS | wc -w) seed(s)"
