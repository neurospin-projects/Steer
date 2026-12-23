#!/bin/bash
# Exp51 PCA extension: deterministic purification of the shared heads (adaptive PCA; shared heads of 32 and 16; continued 128), from B-linear strong. One GPU: the three trained models share their batches.
# Estimated 10-20 min (training 3-6 min, 10 evaluations two at a time, probes of the low-variance directions).
#SBATCH --job-name=v2_exp51pca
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
S="$SCRATCH/icml_v2/steer_v2"; X="$STEER_V2_OUT/exp51_shared_variance"; mkdir -p "$X/eval"; D="$S/exp51_shared_variance"; N() { echo "exp51_pca_$1_s42$2"; }
python "$D/train51pca.py" --workers 22 || exit 1
ev() { if [ ! -f "$X/eval/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$X/eval" --sigmas 0 --n-jobs 11; fi; }
seq_() { for r in "$@"; do ev "$r" || return 1; done; }
F=0; seq_ $(N adaptive) $(N cont128 _at0) $(N dim32 _at0) $(N dim16 _at0) $(N cont128 _at300) & P1=$!; seq_ $(N dim32) $(N dim16) $(N cont128) $(N dim32 _at300) $(N dim16 _at300) & P2=$!; wait $P1 || F=1; wait $P2 || F=1
python "$D/escape51.py" --runs $(N cont128 _at0) $(N cont128) $(N dim32 _at0) $(N dim32) $(N dim16 _at0) $(N dim16) $(N adaptive) --out "$X/eval/EXP51PCA_escape.json" || F=1
[ $F = 0 ] && { python "$D/analyze51pca.py" --dir "$X" --ck "$STEER_V2_OUT/checkpoints" --tb > /dev/null || F=1; }
echo "FINISHED exp51pca failures=$F"; exit $F
