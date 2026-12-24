#!/bin/bash
# Exp51 balanced kernel extension: gradient-balanced kernel removal on all four heads (A: Gaussian mixture, B: Gaussian + polynomial), from B-linear strong. One GPU: kernel diagnostic, then both configurations together.
# The control, linear and fixed-weight kernel runs are those of Exp51KERNEL. Estimated 10-20 min (training 3-8 min, 4 evaluations two at a time, probes of the low-variance directions).
#SBATCH --job-name=v2_exp51bal
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp51_shared_variance"; mkdir -p "$X/eval"; D="$S/exp51_shared_variance"; N() { echo "exp51_bal_$1_s42$2"; }
# guard: if nothing new is printed for 10 min (frozen disk), the job cancels itself and frees the GPU
echo "started on $(hostname) $(date)"
LOG="$STEER_V2_OUT/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
( old=; quiet=0; while sleep "${GUARD_STEP:-30}"; do new=$(cat "$LOG.out" "$LOG.err" 2>/dev/null | wc -c); if [ "$new" = "$old" ]; then quiet=$((quiet + 1)); else quiet=0; old=$new; fi
  [ $quiet -ge 20 ] && { echo "GUARD: silent for 10 min, job cancelled $(date)"; scancel "$SLURM_JOB_ID"; exit; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
python "$D/train51bal.py" --verify || exit 1
python "$D/train51bal.py" --workers 22 || exit 1
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 11; fi; }
two() { ev "$(N $1)" && ev "$(N $1 _at300)"; }
F=0; two gaussbal & P1=$!; two combobal & P2=$!; wait $P1 || F=1; wait $P2 || F=1
python "$D/escape51.py" --runs $(N gaussbal) $(N combobal) --out "$X/eval/EXP51BAL_escape.json" || F=1
[ $F = 0 ] && { python "$D/analyze51bal.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" --tb > /dev/null || F=1; }
echo "FINISHED exp51bal failures=$F"; exit $F
