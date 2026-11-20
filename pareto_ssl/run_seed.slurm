#!/bin/bash
#SBATCH --job-name=pareto_seed
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --partition=gpu_p13
#SBATCH --qos=qos_gpu-t3
#SBATCH --account=FILL_IN_YOUR_ACCOUNT
#SBATCH --array=0-4

# ── User-configurable paths (edit before submitting) ──────────────────────────
PROGRAM_DIR="$WORK/02_champollion_v1/Program"
DATA_DIR="$PROGRAM_DIR/CoMM/data/trifeatures_corr00"
OUT_BASE="$PROGRAM_DIR/pareto_ssl/results_seeds"

# Seeds, one per array task
SEEDS=(42 1 2 3 4)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
OUT_DIR="$OUT_BASE/seed_${SEED}"

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load pytorch-gpu/py3/2.1.1

cd "$PROGRAM_DIR"

echo "========================================"
echo "Array task : $SLURM_ARRAY_TASK_ID"
echo "Seed       : $SEED"
echo "Out dir    : $OUT_DIR"
echo "Node       : $(hostname)"
echo "GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "========================================"

python pareto_ssl/benchmark.py \
    --data_dir "$DATA_DIR" \
    --out_dir  "$OUT_DIR" \
    --seed     "$SEED" \
    --epochs   100 \
    --device   cuda \
    --probe_shots 1

echo "Done — seed $SEED"
