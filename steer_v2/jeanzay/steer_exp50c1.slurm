#!/bin/bash
# STEER_EXP50 C1 = Exp50 C with adapter learning rate x1 = A1 + continuous removal. Trifeature, seed 42. Task 0: C1 from the epoch-30 state of A1 (read only) to 200, evaluation, PCA. Tasks 1, 2: full evaluation of the finished A1, N1. Resubmitting continues.
#SBATCH --job-name=s50c1
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:45:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
R="$SCRATCH/icml_v2"; export STEER_V1_ROOT="$R/v1_snapshot" STEER_V2_OUT="$R/icml_outputs" V1_CKPT_ROOT="$R/v1_ckpts/multibench"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
t=$SLURM_ARRAY_TASK_ID; CF=(C1 A1 N1); c=${CF[$t]}; S="$R/steer_v2"; P="$S/steer_exp50"; F=0
# guard, during checks and training only: if nothing new is printed for 30 min (frozen disk), this task cancels itself and frees the GPU
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_$t"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 60 ] && { echo "GUARD: silent for 30 min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_$t"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; rm -f "$MB_DATA_CATALOG"' EXIT

X="$STEER_V2_OUT/steer_exp50"; K="$STEER_V2_OUT/checkpoints"; N=steer_exp50_${c}_s42; mkdir -p "$X/eval"
ev() { [ -f "$X/eval/$1.json" ] || python "$P/eval50.py" --run "$1" --out "$X/eval" --n-jobs 22 || F=1; }
if [ "$c" = C1 ]; then
  timeout -k 30 600 python "$S/steer_exp50_lr/verify50f.py" --seeds 42 && timeout -k 30 600 python "$P/verify50c.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
  OMP_NUM_THREADS=8 python "$P/train50c.py" --config C1 --workers 20 || exit 1
else                                                                 # a copy of the final weights under the common name; the run folder of A1 / N1 is only read
  O="$K/steer_exp50_lr_${c}_s42"; [ -f "$O/DONE200" ] || { echo "$c has not reached epoch 200"; exit 1; }
  mkdir -p "$K/$N" && cp "$O/snapshots/ep200/"* "$O/train_log.json" "$K/$N/" || exit 1
fi
kill $GUARD 2>/dev/null; ev "$N"
[ -f "$K/${N}_pca/DONE" ] || python "$P/pca50c.py" --run "$N" --workers 16 || F=1
ev "${N}_pcafull"; ev "${N}_pca"
[ "$c" = C1 ] && { ( cd "$S/steer_exp50_lr" && python measure50f.py --run "$N" --epochs 30 40 50 60 80 100 120 150 175 200 --n-jobs 22 --workers 16 ) || F=1; }
( flock 9; { python "$P/analyze50c.py" --dir "$X" --ck "$K" --runs A1 C1 C CN N1 --name C1 && python "$S/steer_exp50_c1/analyze_c1.py" --dir "$X" --measure "$STEER_V2_OUT/steer_exp50_lr/measure"; } > "$LOG.tables.txt" 2>&1 ) 9> "$X/.lock" || F=1
echo "FINISHED steer_exp50 $c failures=$F $(date)"; exit $F
