#!/bin/bash
# STEER_EXP54, Trifeature, seed 42. Task 0: 54E (encoder removal), 1: 54B (encoder and head removal), both from the epoch-30 state of A1 (read only). Tasks 2, 3: evaluation of A1, C1 at the intermediate preferences. Resubmitting continues.
#SBATCH --job-name=s54
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"
module purge
R="$SCRATCH/icml_v2"; export STEER_V1_ROOT="$R/v1_snapshot" STEER_V2_OUT="$R/icml_outputs" V1_CKPT_ROOT="$R/v1_ckpts/multibench"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
t=$SLURM_ARRAY_TASK_ID; CF=(54E 54B A1 C1); c=${CF[$t]}; S="$R/steer_v2"; P="$S/steer_exp50"; Q="$S/steer_exp54"; F=0
# guard, during checks and training only: silent for 30 min (frozen disk) = the task cancels itself
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_$t"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 60 ] && { echo "GUARD: silent for 30 min, task cancelled $(date)"; scancel "${SLURM_ARRAY_JOB_ID}_$t"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; rm -f "$MB_DATA_CATALOG"' EXIT

X="$STEER_V2_OUT/steer_exp50"; K="$STEER_V2_OUT/checkpoints"; N=steer_exp50_${c}_s42; mkdir -p "$X/eval" "$X/eval_edges"
ev() { [ -f "$X/eval/$1.json" ] || python "$P/eval50.py" --run "$1" --out "$X/eval" --n-jobs 22 || F=1; }
if [ $t -lt 2 ]; then
  timeout -k 30 600 python "$Q/verify54.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
  OMP_NUM_THREADS=8 python "$Q/train54.py" --config "$c" --workers 20 || exit 1
else [ -f "$K/$N/DONE" ] || { echo "$N has no final weights yet"; exit 1; }; fi
kill $GUARD 2>/dev/null
[ $t -lt 2 ] && ev "$N"
[ -f "$X/eval_edges/$N.json" ] || python "$Q/eval54.py" --run "$N" --out "$X/eval_edges" --n-jobs 22 || F=1
if [ $t -lt 2 ]; then
  [ -f "$K/${N}_pca/DONE" ] || python "$P/pca50c.py" --run "$N" --workers 16 || F=1
  ev "${N}_pcafull"; ev "${N}_pca"; ( cd "$S/steer_exp50_lr" && python measure50f.py --run "$N" --epochs 30 40 50 60 80 100 120 150 175 200 --n-jobs 22 --workers 16 ) || F=1
fi
( flock 9; { python "$P/analyze50c.py" --dir "$X" --ck "$K" --runs A1 C1 54E 54B --name 54 && python "$Q/analyze54.py" --dir "$X" --measure "$STEER_V2_OUT/steer_exp50_lr/measure"; } > "$LOG.tables.txt" 2>&1 ) 9> "$X/.lock" || F=1
echo "FINISHED steer_exp54 $c failures=$F $(date)"; exit $F
