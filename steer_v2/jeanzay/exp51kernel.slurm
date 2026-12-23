#!/bin/bash
# Exp51 kernel extension (B-nonlinear): kernel variance removal on all four heads, with B-linear strong and no-penalty continuations, from B-linear strong. One GPU: the three configurations train together.
# Estimated 15-25 min (training 5-12 min, 6 evaluations two at a time, probes of the low-variance directions).
#SBATCH --job-name=v2_exp51kern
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
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp51_shared_variance"; mkdir -p "$X/eval"; D="$S/exp51_shared_variance"; N() { echo "exp51_kern_$1_s42$2"; }
python "$D/train51kernel.py" --verify || exit 1
python "$D/train51kernel.py" --workers 22 || exit 1
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 11; fi; }
seq_() { for r in "$@"; do ev "$r" || return 1; done; }
F=0; seq_ $(N kernel5) $(N control) $(N linear5 _at300) & P1=$!; seq_ $(N linear5) $(N kernel5 _at300) $(N control _at300) & P2=$!; wait $P1 || F=1; wait $P2 || F=1
python "$D/escape51.py" --runs exp51_full_linear5_s42 $(N control) $(N linear5) $(N kernel5) --out "$X/eval/EXP51KERNEL_escape.json" || F=1
[ $F = 0 ] && { python "$D/analyze51kernel.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" --tb > /dev/null || F=1; }
echo "FINISHED exp51kernel failures=$F"; exit $F
