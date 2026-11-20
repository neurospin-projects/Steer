#!/bin/bash
# Submit the seed-array job and print how to monitor it.
# Run from:  $WORK/02_champollion_v1/Program/pareto_ssl/
#   bash submit_seeds.sh

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

JOB_ID=$(sbatch --parsable "$SCRIPT_DIR/run_seed.slurm")
echo "Submitted array job $JOB_ID  (5 tasks, seeds 42 1 2 3 4)"
echo ""
echo "Monitor:  squeue -j $JOB_ID"
echo "Logs:     pareto_seed_${JOB_ID}_<task>.out"
echo ""
echo "When all tasks finish, aggregate with:"
echo "  python pareto_ssl/aggregate_seeds.py --seeds_dir \$WORK/02_champollion_v1/Program/pareto_ssl/results_seeds"
