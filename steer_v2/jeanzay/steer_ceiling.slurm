#!/bin/bash
# STEER_CEILING S: plain specialists (encoder 1 only L_U1, encoder 2 only L_U2), matched to steer_exp50_lr P. Seed 42, 200 epochs. Resubmitting continues.
#SBATCH --job-name=sceil
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
echo "started on $(hostname) $(date)"
module purge
R="$SCRATCH/icml_v2"; export STEER_V1_ROOT="$R/v1_snapshot" STEER_V2_OUT="$R/icml_outputs" V1_CKPT_ROOT="$R/v1_ckpts/multibench"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$R/steer_v2"; P="$S/steer_ceiling"; F=0
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_$SLURM_JOB_ID"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 60 ] && { echo "GUARD: silent for 30 min, task cancelled $(date)"; scancel "$SLURM_JOB_ID"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; rm -f "$MB_DATA_CATALOG"' EXIT

timeout -k 30 600 python "$P/verify_ceiling.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
OMP_NUM_THREADS=8 python "$P/train_ceiling.py" --until 200 --workers 20 || exit 1
kill $GUARD 2>/dev/null; ( cd "$S/steer_exp50_lr" && python measure50f.py --run steer_exp50_lr_ceiling_P_s42 --epochs 0 1 5 10 20 30 40 50 100 150 200 --n-jobs 22 --workers 16 ) || F=1
echo "FINISHED steer_ceiling failures=$F $(date)"; exit $F
