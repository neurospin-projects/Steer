#!/bin/bash
# STEER_EXP50_LR: routing x adapter learning rate + plain encoder. Array index = 5 x (seed - 42) + 0 A10, 1 N10, 2 A1, 3 N1, 4 P. UNTIL = 30 (default) or 200 (continues from the saved state of epoch 30). Resubmitting continues.
#SBATCH --job-name=s50lr
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
R="$SCRATCH/icml_v2"; export STEER_V1_ROOT="$R/v1_snapshot" STEER_V2_OUT="$R/icml_outputs" V1_CKPT_ROOT="$R/v1_ckpts/multibench"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
t=$SLURM_ARRAY_TASK_ID; CF=(A10 N10 A1 N1 P); c=${CF[$((t % 5))]}; s=$((42 + t / 5)); UNTIL="${UNTIL:-30}"; S="$R/steer_v2"; P="$S/steer_exp50_lr"; F=0
# guard, during checks and training only: if nothing new is printed for 30 min (frozen disk), this task cancels itself and frees the GPU
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_$t"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 60 ] && { echo "GUARD: silent for 30 min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_$t"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; rm -f "$MB_DATA_CATALOG"' EXIT

X="$STEER_V2_OUT/steer_exp50_lr"; K="$STEER_V2_OUT/checkpoints"; N=steer_exp50_lr_${c}_s$s; EPS="0 1 5 10 20 30"; [ "$UNTIL" -gt 30 ] && EPS="$EPS 40 50 100 150 200"; mkdir -p "$X"
[ "$UNTIL" -gt 30 ] && [ ! -f "$K/$N/state.pt" ] && { echo "no saved state for $N: nothing to continue"; exit 1; }
timeout -k 30 600 python "$P/verify50f.py" --seeds "$s" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
[ "$c" = N10 ] && { timeout -k 30 600 python "$S/steer_exp50/verify50c.py" || exit 1; }
OMP_NUM_THREADS=8 python "$P/train50f.py" --config "$c" --seed "$s" --until "$UNTIL" --workers 20 || exit 1
kill $GUARD 2>/dev/null; ( cd "$P" && python measure50f.py --run "$N" --epochs $EPS --n-jobs 22 --workers 16 ) || F=1
( flock 9; python "$P/analyze50f.py" --dir "$X" --ck "$K" --epoch "$UNTIL" > "$LOG.tables.txt" 2>&1 || F=1 ) 9> "$X/.lock"
echo "FINISHED $N epoch $UNTIL failures=$F $(date)"; exit $F
