#!/bin/bash
# STEER V2 Exp29 (Priority 1): ablations of the Exp27 D recipe -- A (loss weighting), B (independent specialists), C (CLUB).
# Every arm = the D recipe (unified mined U1, 9,600 pairs, 200 epochs, cwes, PaLoRA, 15 preferences per step for cond)
# with ONLY the ablated component changed. Reused: A2 = exp27_cond_d9600unifull, A4 = C2 = exp27_cond_d9600unifullexcl.
# Submitted by submit_exp29.sh.
#   MODE=train  array 0..41 : A1, A3, C1 (cond) | 7 adapter specialists | 4 plain specialists   x seeds 42-44
#   MODE=diag   array 0..47 : simplex_diagnostics on the 42 new runs + A2 and A4 re-run with the cross-head probes (A4 dense)
#   MODE=pairs  single      : R training-pair recognition (pair identity) of every new run
#SBATCH --job-name=v2_exp29
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
E=steer_v2/exp08_steer_preference
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp29_steer_v2_ablations"
BASE=(--exp exp29 --placement all --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified)
COND=(--arm cond --schedule palora)
# job table: "<name> | <arguments>"
JOBS=()
for s in 42 43 44; do JOBS+=("exp29_cond_unifull_uniform_s$s|${COND[*]} --variant unifull_uniform --routing none --loss-weight uniform --seed $s"); done
for s in 42 43 44; do JOBS+=("exp29_cond_unifullexcl_uniform_s$s|${COND[*]} --variant unifullexcl_uniform --routing exclusive --loss-weight uniform --seed $s"); done
for s in 42 43 44; do JOBS+=("exp29_cond_unifullexcl_club0_s$s|${COND[*]} --variant unifullexcl_club0 --routing exclusive --lam-club 0 --seed $s"); done
for p in R U1 U2 C Rh U1h U2h; do for s in 42 43 44; do JOBS+=("exp29_fixed_unifullexcl_${p}_s$s|--arm fixed --lam $p --variant unifullexcl --routing exclusive --seed $s"); done; done
for p in R U1 U2 C; do for s in 42 43 44; do JOBS+=("exp29_off_unifull_${p}_s$s|--arm off --lam $p --variant unifull --routing none --seed $s"); done; done
case "$MODE" in
  train)
    IFS='|' read -r N ARGS <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
    echo "train $N on $(hostname)"
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
    python $E/train.py "${BASE[@]}" $ARGS ;;
  diag)
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    I=$SLURM_ARRAY_TASK_ID; EXTRA=()
    if [ "$I" -lt 42 ]; then IFS='|' read -r N ARGS <<< "${JOBS[$I]}"
    else R=(exp27_cond_d9600unifull exp27_cond_d9600unifullexcl); J=$((I - 42)); N="${R[$((J / 3))]}_s$((42 + J % 3))"; [ $((J / 3)) = 1 ] && EXTRA=(--dense); fi
    [ -f "$CK/$N/cwes_enc_m1.pth" ] || { echo "SKIP: $N has no cwes checkpoint"; exit 0; }
    echo "diagnostics $N ${EXTRA[*]} on $(hostname)"
    python steer_v2/exp28_steer_v2_reference/simplex_diagnostics.py --ckpt "$CK/$N" --which cwes --n-jobs 14 "${EXTRA[@]}" --out "$O/${EXP29_DATE}_diagnostics" ;;
  pairs)
    export OMP_NUM_THREADS=8
    CKS=(); for j in "${JOBS[@]}"; do N="${j%%|*}"; [ -f "$CK/$N/config.json" ] && CKS+=("$CK/$N"); done
    python steer_v2/exp14_datascale/pair_identity.py --ckpts "${CKS[@]}" --which cwes --out "$O/${EXP29_DATE}_pair_identity.json" ;;
  *) echo "MODE must be train|diag|pairs"; exit 1 ;;
esac
