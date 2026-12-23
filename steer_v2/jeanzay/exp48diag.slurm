#!/bin/bash
# Exp48 diagnostics on finished checkpoints (no training): groups, conditional deviations, transport.
#SBATCH --job-name=v2_exp48diag
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=22 MKL_NUM_THREADS=22 OPENBLAS_NUM_THREADS=22 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
python "$SCRATCH/icml_v2/steer_v2/exp48_conditional/diag48.py" --selftest
python "$SCRATCH/icml_v2/steer_v2/exp48_conditional/diag48.py" --out "$STEER_V2_OUT/exp48_conditional" --n-jobs 22
