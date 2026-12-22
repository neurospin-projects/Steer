#!/bin/bash
# STEER V2 Experiment 45 (offline, no training): Exp42 perturbation = removal or only fixed-probe inaccessibility? + Exp44 displacement.
#   MODE=smoke   : removal45 --small on one checkpoint + disp45; prints "SMOKE OK"
#   MODE=removal : array over the 9 semgrad42 checkpoints (exp45_tasks.txt)
#   MODE=disp    : disp45 (Exp44 snapshots vs Exp27 s42, and the Exp42 C1 perturbation of the same u)
#SBATCH --job-name=v2_exp45
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; E45="$S/exp45_removal_check"; O="$STEER_V2_OUT/exp45_removal_check/${EXP45_DATE:?set EXP45_DATE}"
mkdir -p "$O/removal" "$O/disp" "$O/smoke"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$MODE" in
  smoke)
    python "$E45/removal45.py" --run exp27_cond_d9600unifullexcl_s42 --small --out "$O/smoke"
    python "$E45/disp45.py" --n-train 512 --n-held 512 --out "$O/smoke"
    echo "SMOKE OK" ;;
  removal)
    run=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp45_tasks.txt"); [ -n "$run" ] || exit 0
    python "$E45/removal45.py" --run "$run" --out "$O/removal" ;;
  disp)
    python "$E45/disp45.py" --out "$O/disp" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
