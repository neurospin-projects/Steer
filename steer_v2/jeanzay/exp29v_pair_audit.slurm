#!/bin/bash
# STEER V2 Exp29 verification (inference only, no training): tie-aware, bidirectional pair-retrieval audit with controls,
# at each specialist's TRAINING preference and at lambda = R (out-of-distribution diagnostic), on the Exp29 specialists,
# the Exp27 / Exp29 conditional arms, and the Exp14 / Exp14b runs whose memorisation results used pair_identity.py.
#SBATCH --job-name=v2_exp29v_pairs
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
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
CK="$STEER_V2_OUT/checkpoints"
L=()
for s in 42 43 44; do
  for p in C U2h R U1 U2 Rh U1h; do L+=("$CK/exp29_fixed_unifullexcl_${p}_s$s"); done
  for p in R U1 U2 C; do L+=("$CK/exp29_off_unifull_${p}_s$s"); done
  for n in exp29_cond_unifull_uniform exp27_cond_d9600unifull exp27_cond_d9600unifullexcl exp14_cond_d9600 exp14_cond_d9600u4; do L+=("$CK/${n}_s$s"); done
done
python steer_v2/exp29_steer_v2_ablations/audit_pair_retrieval.py --ckpts "${L[@]}" --which cwes \
  --out "$STEER_V2_OUT/exp29_steer_v2_ablations/$(date +%Y%m%d)_pair_retrieval_audit.json"
