#!/bin/bash
# Exp48: one array task per architecture (0 = original 512/256, 1 = reduced 256/64). Stage A -> its evaluation and label-free gate -> the standard and
# conditional continuations IN PARALLEL on the same GPU from that one stage-A checkpoint, each followed by its own evaluation. Finished parts are skipped.
#SBATCH --job-name=v2_exp48
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:15:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; O="$STEER_V2_OUT/exp48_conditional/eval"; SEED="${SEED:-42}"; mkdir -p "$O"
AR=(orig red); A=${AR[$SLURM_ARRAY_TASK_ID]}
ev() { if [ ! -f "$O/$1.json" ]; then python "$S/exp47b_bottleneck/eval47b.py" --run "$1" --out "$O" --sigmas 0 --n-jobs "$2"; fi; }
if [ "$A" = orig ]; then python "$S/exp48_conditional/train48.py" --verify; fi
python "$S/exp48_conditional/train48.py" --arch "$A" --stage A --seed "$SEED" --workers 22
ev "exp48_${A}_stageA_s$SEED" 22
branch() { python "$S/exp48_conditional/train48.py" --arch "$A" --stage B --unique "$1" --seed "$SEED" --workers 11 && ev "exp48_${A}_$1_s$SEED" 11; }
branch std & P1=$!
branch cond & P2=$!
F=0; wait $P1 || F=1; wait $P2 || F=1
echo "FINISHED $A failures=$F"; exit $F
