#!/bin/bash
# Exp47 (Step A): noise sweep on 18 existing Exp27 / Exp29 checkpoints. Evaluation only; one checkpoint per task (steer_v2/exp47_noise_sweep/runs47.txt).
# Measured: 1.3 min for one evaluation point (local H100); conditional models have 4 points (~5 min).
#SBATCH --job-name=v2_exp47
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:15:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; O="$STEER_V2_OUT/exp47_noise_sweep/eval"; mkdir -p "$O"
R=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/exp47_noise_sweep/runs47.txt")
test -n "$R"; test -f "$STEER_V2_OUT/checkpoints/$R/enc_m1.pth" || { echo "MISSING WEIGHTS $R"; exit 3; }
echo "task $SLURM_ARRAY_TASK_ID -> $R"
if [ ! -f "$O/${R}__noise.json" ]; then python "$S/exp47_noise_sweep/noise47.py" --run "$R" --out "$O"; fi
echo "DONE $R"
