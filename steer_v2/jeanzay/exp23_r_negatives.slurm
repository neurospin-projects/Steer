#!/bin/bash
# STEER V2 Exp23 DIAGNOSTIC (inference only, no training): same-shape false negatives in the cross-modal R objective over
# training, for the Exp14 conditional B_all runs A (2,400 pairs), B (9,600) and B4 (9,600, 4x updates), seeds 42-44, at
# ep025 / ep050 / ep100 / ep150 / cwes / final, plus the Exp08 fixed R / fixed C / conditional references (best / final).
#   sbatch steer_v2/jeanzay/exp23_r_negatives.slurm        (single job; outputs exp23_r_memorisation/<date>_r_negatives)
#SBATCH --job-name=v2_exp23_diag
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp23_r_memorisation/$(date +%Y%m%d)_r_negatives"
RUNS=(); for v in d2400 d9600 d9600u4; do for s in 42 43 44; do RUNS+=("exp14_cond_${v}_s$s"); done; done
python steer_v2/exp23_r_memorisation/diagnose_r_negatives.py --ckpts "$CK" --runs "${RUNS[@]}" --which ep025 ep050 ep100 ep150 cwes final --out "$O"
REF=(); for a in fixed_R fixed_C cond; do for s in 42 43 44; do REF+=("exp08_${a}_s$s"); done; done
python steer_v2/exp23_r_memorisation/diagnose_r_negatives.py --ckpts "$CK" --runs "${REF[@]}" --which best final --out "$O"
