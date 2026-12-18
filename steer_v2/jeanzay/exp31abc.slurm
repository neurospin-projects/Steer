#!/bin/bash
# STEER V2.1 investigation (Experiments 31A / 31B / 31C). STEER V2.0 (Exp27 D) is the frozen reference and is not modified.
#   MODE=quality  array 0..26 : 31A representation-quality audit (inference only): 9 models x seeds 42-44
#   MODE=grad     array 0..8  : 31B base-backbone gradient-interaction audit (inference only): D, A2, P_C x seeds (best/cwes/final)
#   MODE=train31c array 0..5  : 31C base-encoder learning-rate multiplier 0.5 | 0.1 x seeds (ONLY via submit_exp31c.sh)
#   MODE=diag31c  array 0..5  : simplex_diagnostics of the 31C runs
#SBATCH --job-name=v2_exp31abc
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
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
O="$STEER_V2_OUT"; CK="$O/checkpoints"; I=$SLURM_ARRAY_TASK_ID; S=$((42 + I % 3)); J=$((I / 3))
XD="$O/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
case "$MODE" in
  quality)
    export OMP_NUM_THREADS=1; M=(D P_C P_R P_U1 P_U2 "SimCLR+mined" SimCLR CoMM FactorCL)
    python steer_v2/exp31a_quality_audit/quality_audit.py --model "${M[$J]}" --seed $S --n-jobs 14 --out "$O/exp31a_quality_audit/${EXP_DATE}_audit" ;;
  grad)
    export OMP_NUM_THREADS=8; N=(exp27_cond_d9600unifullexcl exp27_cond_d9600unifull exp29_off_unifull_C)
    python steer_v2/exp31b_gradient_interaction/gradient_interaction.py --run "${N[$J]}_s$S" --out "$O/exp31b_gradient_interaction/${EXP_DATE}_audit" ;;
  train31c)
    export OMP_NUM_THREADS=8; MU=(0.5 0.1)
    python steer_v2/exp08_steer_preference/train.py --exp exp29 --arm cond --schedule palora --placement all --epochs 200 --cwes \
      --extra-train "$XD" --samples-per-epoch 2400 --routing exclusive --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified \
      --variant "unifullexcl_blr${MU[$J]}" --base-lr-mult "${MU[$J]}" --seed $S ;;
  diag31c)
    export OMP_NUM_THREADS=1; MU=(0.5 0.1); N="exp29_cond_unifullexcl_blr${MU[$J]}_s$S"
    [ -f "$CK/$N/cwes_enc_m1.pth" ] || { echo "SKIP: $N"; exit 0; }
    python steer_v2/exp28_steer_v2_reference/simplex_diagnostics.py --ckpt "$CK/$N" --which cwes --n-jobs 14 --out "$O/exp31c_backbone_lr/${EXP_DATE}_diagnostics" ;;
  *) echo "MODE?"; exit 1 ;;
esac
