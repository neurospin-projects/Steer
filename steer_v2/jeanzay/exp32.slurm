#!/bin/bash
# STEER V2 Experiment 32 (inference / gradients only; STEER V2.0 = Exp27 D frozen, no optimiser step, no checkpoint written)
#   MODE=strength array 0..2 : Part A, layer-specific adapter multipliers (screen + validation selection + Stage 2), seeds 42-44
#   MODE=grad     array 0..2 : Part B, inter-preference gradients (best / cwes / final) + forward-interaction counterfactuals
#SBATCH --job-name=v2_exp32
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=16:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
S=$((42 + SLURM_ARRAY_TASK_ID)); O="$STEER_V2_OUT/exp32_adapter_strength_and_interference"; E=steer_v2/exp32_adapter_strength_and_interference
case "$MODE" in
  strength) export OMP_NUM_THREADS=1; python $E/adapter_strength.py --seed $S --n-jobs 14 --out "$O/${EXP_DATE}_part_a" ;;
  grad)     export OMP_NUM_THREADS=8; python $E/preference_gradients.py --run exp27_cond_d9600unifullexcl_s$S --out "$O/${EXP_DATE}_part_b" ;;
  *) echo "MODE?"; exit 1 ;;
esac
