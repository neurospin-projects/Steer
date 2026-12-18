#!/bin/bash
# STEER V2 Experiment 35: CLUB strength, information leakage and semantic specialisation (MOSEI multitask, AV-MNIST, Trifeature reference).
# One command per array index from steer_v2/jeanzay/exp35_tasks/<MODE>.txt. Submitted by submit_exp35.sh.
#   MODE=smoke  : every Exp35 script at small size + the analysis; ends with "SMOKE OK"
#   MODE=train (0..47) | ds_existing | enc_existing | diag_existing | dep_existing | grad_existing | synth
#        ds_new | enc_new | diag_new | dep_new | grad_new | signal
#SBATCH --job-name=v2_exp35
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
S="$SCRATCH/icml_v2/steer_v2"; TRN="$S/exp31_real_world/train_mb_v2.py"; E33="$S/exp33_real_world_audit"; E34="$S/exp34_real_specialists"; E35="$S/exp35_club_strength"
O="$STEER_V2_OUT/exp35_club/${EXP35_DATE:?set EXP35_DATE}"; CK35="$STEER_V2_OUT/exp35_club/checkpoints"
export TRN E33 E34 E35 O CK35
case "$MODE" in
  smoke)
    X="$O/smoke"
    python "$TRN" --dataset avmnist --seed 42 --mode cond --routing exclusive --lam-club 1 --ckpt-root "$X/ckpt" --tag _smoke --epochs 2 --max-batches 4 --snapshot-epochs 1 --no-resume
    python "$E35/signal35.py" --out "$X/signal"
    python "$E35/clubgrad35.py" --dataset avmnist --model V2_exclusive --seed 42 --out "$X/clubgrad" --n-batches 1
    python "$E35/clubgrad35.py" --dataset mosei_multitask --model V2_matched --seed 42 --out "$X/clubgrad" --n-batches 1
    python "$E35/real35.py" --dataset mosei_multitask --model V2_exclusive --seed 42 --out "$X/dep" --points C --small
    python "$E35/real35.py" --dataset avmnist --model V2_matched --seed 42 --out "$X/dep" --small
    python "$E35/synth35.py" --run exp27_cond_d9600unifullexcl_s42 --out "$X/synth" --small
    python "$E33/encoder_diag.py" --dataset avmnist --model V2_exclusive --seed 42 --out "$X/encoder" --val-batches 2 --train-batches 2 --n-rep 200 --side 4
    python "$E33/downstream.py" --dataset avmnist --model V2_matched --seed 42 --out "$X/downstream" --max-train 1500 --blocks landscape,components,lowlabel --lowlabel-reps fused_fixed,h1+h2,R_fused,u1,u2 --jobs 8
    python "$E34/diagnostics34.py" --dataset avmnist --model V2_matched --seed 42 --out "$X/diag" --max-train 1500 --jobs 8
    python "$E35/analyze35.py" --root "$X"
    echo "SMOKE OK" ;;
  signal) python "$E35/signal35.py" --out "$O/signal" ;;
  train|synth|ds_existing|enc_existing|diag_existing|dep_existing|grad_existing|ds_new|enc_new|diag_new|dep_new|grad_new)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp35_tasks/$MODE.txt"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; eval "$cmd" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
rm -f "$MB_DATA_CATALOG"
