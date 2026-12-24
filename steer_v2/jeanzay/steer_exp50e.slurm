#!/bin/bash
# STEER_EXP50 E (acquisition-balanced Continuous STEER), Trifeature, seed 42: checks, training from scratch with live validation, final evaluation, adaptive PCA before / after, learning-curve diagnostic. Resubmitting continues it.
#SBATCH --job-name=s50e
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
echo "started on $(hostname) $(date)"
module purge
R="$SCRATCH/icml_v2"; export STEER_V1_ROOT="$R/v1_snapshot" STEER_V2_OUT="$R/icml_outputs" V1_CKPT_ROOT="$R/v1_ckpts/multibench"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$R/steer_v2"; P="$S/steer_exp50"; F=0
# guard, during checks and training only: if nothing new is printed for 30 min (frozen disk), this task cancels itself and frees the GPU
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 60 ] && { echo "GUARD: silent for 30 min, task cancelled $(date)"; scancel "${SLURM_JOB_ID}"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; rm -f' EXIT

X="$STEER_V2_OUT/steer_exp50"; K="$STEER_V2_OUT/checkpoints"; N=steer_exp50_E_s42; mkdir -p "$X/eval"
ev() { [ -f "$X/eval/$1.json" ] || python "$P/eval50.py" --run "$1" --out "$X/eval" --n-jobs 22 || F=1; }
timeout -k 30 600 python "$P/verify50c.py" || { echo "checks failed, or the start froze for 10 min"; exit 1; }
OMP_NUM_THREADS=8 python "$P/train50c.py" --config E --workers 20 || exit 1
kill $GUARD 2>/dev/null; ev "$N"
[ -f "$K/${N}_pca/DONE" ] || python "$P/pca50c.py" --run "$N" --workers 16 || F=1
ev "${N}_pcafull"; ev "${N}_pca"
python "$P/acq50.py" --out "$X/acq" --workers 16 --items $(for e in 010 020 030 040 050 100 150 200; do echo "E=$K/$N/snapshots/ep$e=$e"; done) || F=1
( flock 9; python "$P/analyze50c.py" --dir "$X" --ck "$K" > "$LOG.tables.txt" 2>&1 || F=1 ) 9> "$X/.lock"
echo "FINISHED steer_exp50 E failures=$F $(date)"; exit $F
