#!/bin/bash
# STEER_EXP50: end-to-end STEER, control (task 0 = A) and with removal inside the objectives (task 1 = B). One GPU each: checks, training from scratch, evaluation at 10 preferences.
# Exp27 D, same number of updates and preferences, took 105 min; estimated 1.5-2 h. Resubmitting continues an interrupted training from its last saved epoch (every 10 epochs).
#SBATCH --job-name=steer_exp50
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
ROOT="${STEER_ROOT:-$SCRATCH/icml_v2}"      # STEER_ROOT: another disk (submit_steer_exp50_work.sh)
export STEER_V1_ROOT="$ROOT/v1_snapshot" STEER_V2_OUT="$ROOT/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
D="$ROOT/steer_v2/steer_exp50"; X="$STEER_V2_OUT/steer_exp50"; C=(A B); c=${C[$SLURM_ARRAY_TASK_ID]}; mkdir -p "$X/eval"
timeout -k 30 600 python "$D/verify50.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
OMP_NUM_THREADS=8 python "$D/train50.py" --config "$c" --workers 20 || exit 1
[ -f "$X/eval/steer_exp50_${c}_s42.json" ] || python "$D/eval50.py" --run "steer_exp50_${c}_s42" --out "$X/eval" --n-jobs 22 || exit 1
echo "FINISHED steer_exp50 $c $(date)"
