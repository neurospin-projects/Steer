#!/bin/bash
# steer_exp50_heads: task 0 = A (original gradient routing), task 1 = B (heads trained with equal weights over their active preferences and the centroid). Both: continuous conditioning, removal, from scratch.
# One GPU each: checks, training with quick probes every 10 epochs, full evaluation at epoch 100 while training continues, final evaluation, adaptive PCA. Estimated 65-85 min (Exp50 took 52-58 min to train; the cost per update is about the same).
# Resubmitting continues an interrupted training from its last saved epoch (every 10 epochs).
#SBATCH --job-name=s50_heads
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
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
D="$ROOT/steer_v2/steer_exp50_heads"; X="$STEER_V2_OUT/steer_exp50_heads"; C=(A B); c=${C[$SLURM_ARRAY_TASK_ID]}; R="steer_exp50_heads_${c}_s42"; K="$STEER_V2_OUT/checkpoints"; mkdir -p "$X/eval"
ev() { [ -f "$X/eval/$1.json" ] || python "$ROOT/steer_v2/steer_exp50/eval50.py" --run "$1" --out "$X/eval" --n-jobs "$2"; }
# guard, during checks and training only: if nothing new is printed for 20 min (frozen disk), this task cancels itself and frees the GPU
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 40 ] && { echo "GUARD: silent for 20 min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
timeout -k 30 600 python "$D/verify50h.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
( until [ -f "$K/${R}_ep100/DONE" ]; do sleep 20; done; ev "${R}_ep100" 6 > "$LOG.ep100.txt" 2>&1; echo "epoch 100 evaluated: $X/eval/${R}_ep100.json" ) & MID=$!      # full evaluation at mid-training, in parallel
OMP_NUM_THREADS=8 python "$D/train50h.py" --config "$c" --workers 16 || { kill $MID 2>/dev/null; exit 1; }
kill $GUARD 2>/dev/null      # evaluations may be silent for longer
wait $MID; ev "${R}_ep100" 22 && ev "$R" 22 && python "$D/pca50h.py" --run "$R" && ev "${R}_pcafull" 22 && ev "${R}_pca" 22 || exit 1
( flock 9; [ -f "$X/eval/steer_exp50_heads_A_s42_pca.json" ] && [ -f "$X/eval/steer_exp50_heads_B_s42_pca.json" ] && python "$D/analyze50h.py" --dir "$X" --ck "$K" > /dev/null ) 9> "$X/.lock"      # tables, once both are there
echo "FINISHED steer_exp50_heads $c $(date)"
