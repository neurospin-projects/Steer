#!/bin/bash
# Exp48 extension: encoder 256, heads 128. Stage A (shared) -> evaluation and label-free gate -> E (cond) and F (condmine) IN PARALLEL on one GPU, each followed
# by its own evaluation. Measured for Exp48: 16 min per task; F loads 50 % more images.
#SBATCH --job-name=v2_exp48ext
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
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; O="$STEER_V2_OUT/exp48_conditional/eval"; SEED="${SEED:-42}"; mkdir -p "$O"
A=red128
ev() { if [ ! -f "$O/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$O" --sigmas 0 --n-jobs "$2"; fi; }
python "$S/exp48_conditional/train48.py" --verify
python "$S/exp48_conditional/train48.py" --arch "$A" --stage A --seed "$SEED" --workers 22       # worker counts as in Exp48: same batches and augmentations as D
ev "exp48_${A}_stageA_s$SEED" 22
branch() { python "$S/exp48_conditional/train48.py" --arch "$A" --stage B --unique "$1" --seed "$SEED" --workers 11 && ev "exp48_${A}_$1_s$SEED" 11; }
branch cond & P1=$!
branch condmine & P2=$!
F=0; wait $P1 || F=1; wait $P2 || F=1
echo "FINISHED $A failures=$F"; exit $F
