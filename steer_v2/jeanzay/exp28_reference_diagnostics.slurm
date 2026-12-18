#!/bin/bash
# STEER V2 Exp28: inference-only diagnostics of the Exp27 arms A, B, C, D (frozen cwes checkpoints, no encoder training):
# complete preference simplex (22 points + adapters off), probes at k = 1 / 25 / full, information lower bounds (linear and
# MLP decoders), adapter-family ablations (strengths, removal with / without renormalisation), geometry, cross-preference
# transfer, layer-wise specialisation. Submitted by submit_exp28.sh.
#   MODE=diag   array 0..11 : A | B | C | D x seeds 42-44
#SBATCH --job-name=v2_exp28
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
CK="$STEER_V2_OUT/checkpoints"
NAMES=(exp14_cond_d9600 exp27_cond_d9600excl exp27_cond_d9600unifull exp27_cond_d9600unifullexcl)
RUNS=(); for i in 0 1 2 3; do for s in 42 43 44; do RUNS+=("$i $s"); done; done
case "$MODE" in
  diag)
    read -r I S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    N="${NAMES[$I]}_s$S"
    echo "exp28 diagnostics $N on $(hostname)"
    python steer_v2/exp28_steer_v2_reference/simplex_diagnostics.py --ckpt "$CK/$N" --which cwes --n-jobs 14 \
      --out "$STEER_V2_OUT/exp28_steer_v2_reference/${EXP28_DATE}_diagnostics" ;;
  *) echo "MODE must be diag"; exit 1 ;;
esac
