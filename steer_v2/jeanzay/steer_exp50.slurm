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
# guard, during checks and training only: if nothing new is printed for 20 min (frozen disk), this task cancels itself and frees the GPU
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 40 ] && { echo "GUARD: silent for 20 min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
timeout -k 30 600 python "$D/verify50.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
OMP_NUM_THREADS=8 python "$D/train50.py" --config "$c" --workers 20 || exit 1
kill $GUARD 2>/dev/null      # evaluations may be silent for longer
[ -f "$X/eval/steer_exp50_${c}_s42.json" ] || python "$D/eval50.py" --run "steer_exp50_${c}_s42" --out "$X/eval" --n-jobs 22 || exit 1
echo "FINISHED steer_exp50 $c $(date)"
