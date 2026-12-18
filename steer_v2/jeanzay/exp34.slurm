#!/bin/bash
# STEER V2 Experiment 34: fixed-preference specialists on MOSEI multitask (primary) and AV-MNIST (secondary).
# One command per array index from steer_v2/jeanzay/exp34_tasks/<MODE>.txt (variables expanded here). Submitted by submit_exp34.sh.
#   MODE=smoke                 : every Exp34 script at small size (+ the analysis); ends with "SMOKE OK"
#   MODE=train  array 0..47    : specialist trainings (B1 plain R/U1/U2, B1 U1/U2 without CLUB, B2 matched R/U1/U2; seeds 42-44)
#   MODE=sup    array 0..17    : supervised task x modality references
#   MODE=ds | enc | diag  array 0..77 ; MODE=grad array 0..11 : evaluations on frozen checkpoints
#SBATCH --job-name=v2_exp34
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs" V1_CKPT_ROOT="$SCRATCH/icml_v2/v1_ckpts/multibench"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.json"
bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; TRN="$S/exp31_real_world/train_mb_v2.py"; E33="$S/exp33_real_world_audit"; E34="$S/exp34_real_specialists"
O="$STEER_V2_OUT/exp34_specialists/${EXP34_DATE:?set EXP34_DATE}"; CK34="$STEER_V2_OUT/exp34_specialists/checkpoints"
export TRN E33 E34 O CK34
case "$MODE" in
  smoke)
    X="$O/smoke"
    python "$TRN" --dataset mosei_multitask --seed 42 --mode plain --routing none --fixed-lam 1,0,0 --lam-club 0.25 --ckpt-root "$X/ckpt" --tag _smoke --epochs 1 --max-batches 5 --no-resume
    python "$TRN" --dataset avmnist --seed 42 --mode fixedC --routing exclusive --fixed-lam 0,1,0 --lam-club 0.25 --ckpt-root "$X/ckpt" --tag _smoke --epochs 1 --max-batches 5 --no-resume
    python "$E34/supervised34.py" --dataset mosei_multitask --inputs both --seed 42 --out "$X/supervised" --epochs 1 --max-batches 5
    python "$E34/supervised34.py" --dataset avmnist --inputs M1 --seed 42 --out "$X/supervised" --epochs 1 --max-batches 5
    python "$E34/diagnostics34.py" --dataset mosei_multitask --model V2_plain --seed 42 --out "$X/diag" --max-train 1500 --jobs 8
    python "$E34/diagnostics34.py" --dataset avmnist --model V2_matched --seed 42 --out "$X/diag" --max-train 1500 --jobs 8
    python "$E33/downstream.py" --dataset avmnist --model V2_plain --seed 42 --out "$X/downstream" --max-train 1500 --blocks landscape,components,lowlabel --lowlabel-reps fused_fixed,h1+h2,R_fused,u1,u2 --jobs 8
    python "$E33/encoder_diag.py" --dataset mosei_multitask --model V2_matched --seed 42 --out "$X/encoder" --val-batches 2 --train-batches 2 --n-rep 200 --side 4
    python "$E34/gradients34.py" --dataset avmnist --model V2_exclusive --seed 42 --out "$X/gradients" --n-batches 1
    python "$E34/analyze34.py" --root "$X"
    echo "SMOKE OK" ;;
  train|sup|ds|enc|diag|grad)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp34_tasks/$MODE.txt"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; eval "$cmd" ;;
  *) echo "MODE must be smoke|train|sup|ds|enc|diag|grad"; exit 1 ;;
esac
rm -f "$MB_DATA_CATALOG"
