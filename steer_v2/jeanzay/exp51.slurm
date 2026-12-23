#!/bin/bash
# Exp51 (B-linear): within-group variance penalty on the shared heads, from Exp48 F. One GPU: both arms in parallel, each followed by its two evaluations.
# Estimated 10-15 min (about 5 min of training per arm, limited by image loading; 1 min per evaluation).
#SBATCH --job-name=v2_exp51
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp51_shared_variance"; SEED=42; mkdir -p "$X/eval"
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 11; fi; }
run() { python "$S/exp51_shared_variance/train51.py" --arm "$1" --seed "$SEED" --workers 11 && ev "exp51_$1_s${SEED}_at300" && ev "exp51_$1_s$SEED"; }
F=0; run control & P1=$!; run linear & P2=$!; wait $P1 || F=1; wait $P2 || F=1
[ $F = 0 ] && { python "$S/exp51_shared_variance/analyze51.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" --before "$STEER_V2_OUT/exp48_conditional/eval/exp48_red128_condmine_s42.json" --tb > /dev/null || F=1; }
echo "FINISHED exp51 failures=$F"; exit $F
