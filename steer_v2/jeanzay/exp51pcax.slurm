#!/bin/bash
# Exp51 adaptive PCA on the four heads (B-linear strong, Exp51KERNEL, Exp51BAL A and B). No training. One GPU: projection, 8 evaluations two at a time, probes of the retained and tiny directions.
# Estimated 6-12 min. The job cancels itself if it prints nothing for 10 min.
#SBATCH --job-name=v2_exp51pcax
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:25:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp51_shared_variance"; mkdir -p "$X/eval"; D="$S/exp51_shared_variance"; N() { echo "exp51_pca4_$1_s42"; }
# guard: if nothing new is printed for 10 min (frozen disk), the job cancels itself and frees the GPU
echo "started on $(hostname) $(date)"
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 20 ] && { echo "GUARD: silent for 10 min, job cancelled $(date)"; scancel "$SLURM_JOB_ID"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
python "$D/pca51all.py" --workers 22 || exit 1
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 11; fi; }
seq_() { for r in "$@"; do ev "$r" || return 1; done; }
F=0; seq_ $(N linear5_full) $(N kernel5_full) $(N gaussbal_full) $(N combobal_full) & P1=$!; seq_ $(N linear5_adaptive) $(N kernel5_adaptive) $(N gaussbal_adaptive) $(N combobal_adaptive) & P2=$!; wait $P1 || F=1; wait $P2 || F=1
python "$D/escape51.py" --runs $(for c in linear5 kernel5 gaussbal combobal; do N ${c}_full; N ${c}_adaptive; done) --out "$X/eval/EXP51PCA4_escape.json" || F=1
[ $F = 0 ] && { python "$D/analyze51pcax.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" > /dev/null || F=1; }
echo "FINISHED exp51pcax failures=$F"; exit $F
