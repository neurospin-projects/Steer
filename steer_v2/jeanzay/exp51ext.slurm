#!/bin/bash
# Exp51 extension: variance-based removal on all four heads, linear (weight 1 and 5) and whitened, with a control, from Exp48 F. One GPU: the four configurations train together on the same batches.
# Estimated 15-25 min (training 5-12 min, 8 evaluations two at a time, low-variance probes).
#SBATCH --job-name=v2_exp51ext
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" || exit 1
cd "$STEER_V1_ROOT" || exit 1
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp51_shared_variance"; mkdir -p "$X/eval"; D="$S/exp51_shared_variance"; F48=exp48_red128_condmine_s42
python "$D/train51full.py" --verify || exit 1
python "$D/train51full.py" --workers 22 || exit 1
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 11; fi; }
two() { ev "exp51_full_$1_s42_at300" && ev "exp51_full_$1_s42" && ev "exp51_full_$2_s42_at300" && ev "exp51_full_$2_s42"; }
F=0; two control linear & P1=$!; two linear5 white & P2=$!; wait $P1 || F=1; wait $P2 || F=1
python "$D/escape51.py" --runs $F48 exp51_full_control_s42 exp51_full_linear_s42 exp51_full_linear5_s42 exp51_full_white_s42 --out "$X/eval/EXP51EXT_escape.json" || F=1
[ $F = 0 ] && { python "$D/analyze51full.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" --before "$STEER_V2_OUT/exp48_conditional/eval/$F48.json" --tb > /dev/null || F=1; }
echo "FINISHED exp51ext failures=$F"; exit $F
