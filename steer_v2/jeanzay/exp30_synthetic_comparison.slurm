#!/bin/bash
# STEER V2 Exp30 (Phase 2): synthetic benchmark comparison. Submitted by submit_exp30.sh.
#   MODE=trainv1   array 0..14 : SimCLR, CLIP, GMC, CoMM, FactorCL(-heads) x seeds -- ORIGINAL V1 code, V2 data, 3,600 updates
#   MODE=trainv2   array 0..14 : V1-STEER native / mined, pref-indep native, matched-capacity native, SimCLR+mined x seeds
#   MODE=evalfixed array 0..17 : random + the 5 V1 methods x seeds   (eval_fixed_methods.py)
#   MODE=diag      array 0..14 : simplex_diagnostics of the 5 V2-code arms x seeds
#   MODE=readout   array 0..17 : adaptive read-out control on 6 models x seeds (eval_adaptive_readout.py)
#SBATCH --job-name=v2_exp30
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=08:00:00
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
D=steer_v2/exp30_synthetic_comparison
O="$STEER_V2_OUT/exp30_synthetic_comparison"
CK="$STEER_V2_OUT/checkpoints"
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
I=$SLURM_ARRAY_TASK_ID; S=$((42 + I % 3)); J=$((I / 3))
V1M=(simclr_both clip gmc comm factorcl_heads)
BASE=(--exp exp29 --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400 --seed $S)
MINED=(--u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified)
V2N=(exp29_cond_v1steer_native exp29_cond_v1steer_mined exp29_off_native_C exp29_fixed_nativeexcl_C exp29_off_simclrmined_U1U2)
RO=(exp29_off_native_C exp29_fixed_nativeexcl_C exp29_off_unifull_C exp29_fixed_unifullexcl_C exp29_cond_v1steer_native exp27_cond_d9600unifullexcl)
case "$MODE" in
  trainv1)  export OMP_NUM_THREADS=8; python $D/train_v1_method.py --method "${V1M[$J]}" --seed $S ;;
  trainv2)
    export OMP_NUM_THREADS=8; E=steer_v2/exp08_steer_preference/train.py
    case $J in
      0) python $E "${BASE[@]}" --arm cond --placement final --schedule steer --routing none --variant v1steer_native ;;
      1) python $E "${BASE[@]}" --arm cond --placement final --schedule steer --routing none --variant v1steer_mined "${MINED[@]}" ;;
      2) python $E "${BASE[@]}" --arm off --lam C --placement all --routing none --variant native ;;
      3) python $E "${BASE[@]}" --arm fixed --lam C --placement all --routing exclusive --variant nativeexcl ;;
      4) python $E "${BASE[@]}" --arm off --lam U1U2 --placement all --routing none --lam-club 0 --variant simclrmined "${MINED[@]}" ;;
    esac ;;
  evalfixed)
    export OMP_NUM_THREADS=1; M=(random "${V1M[@]}"); m=${M[$J]}
    [ "$m" = random ] || [ -f "$O/checkpoints/${m}_s$S/manifest.json" ] || { echo "SKIP: $m s$S not trained"; exit 0; }
    python $D/eval_fixed_methods.py --method $m --seed $S --n-jobs 14 --out "$O/${EXP30_DATE}_fixed" ;;
  diag)
    export OMP_NUM_THREADS=1; N="${V2N[$J]}_s$S"
    [ -f "$CK/$N/cwes_enc_m1.pth" ] || { echo "SKIP: $N"; exit 0; }
    python steer_v2/exp28_steer_v2_reference/simplex_diagnostics.py --ckpt "$CK/$N" --which cwes --n-jobs 14 --out "$O/${EXP30_DATE}_diagnostics" ;;
  readout)
    export OMP_NUM_THREADS=1; N="${RO[$J]}_s$S"
    [ -f "$CK/$N/cwes_enc_m1.pth" ] || { echo "SKIP: $N"; exit 0; }
    python $D/eval_adaptive_readout.py --ckpt "$CK/$N" --n-jobs 14 --out "$O/${EXP30_DATE}_readout" ;;
  *) echo "MODE?"; exit 1 ;;
esac
