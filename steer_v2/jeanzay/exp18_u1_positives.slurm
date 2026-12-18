#!/bin/bash
# STEER V2 Exp18: U1 objective follow-up on fixed-preference models (as Exp13). Submitted by submit_exp18.sh.
#   MODE=train    array 0..23 : {shapeneg T=0.3, shapeneg T=1.0, nnpos A=0.5, nnpos A=1.0} x {fixed U1, fixed C} x seeds 42-44
#   MODE=probe    array 0..23 : best checkpoint of run i, probe.py --exp exp18 (Exp09 protocol, both test sets)
#   MODE=summary  single      : diagnose_u1.py (Exp08 fixed U1 / C, Exp13 T=0.1, the 4 Exp18 variants) then analyze_hardneg.py --exp18
#SBATCH --job-name=v2_exp18
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
E=steer_v2/exp08_steer_preference
VAR=("shapeneg --shape-temp 0.3" "shapeneg --shape-temp 1.0" "nnpos --nn-weight 0.5" "nnpos --nn-weight 1.0")
TAG=(shapeneg_t0.3 shapeneg_t1 nnpos_a0.5 nnpos_a1)
RUNS=()
for v in 0 1 2 3; do for l in U1 C; do for s in 42 43 44; do RUNS+=("$v $l $s"); done; done; done
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp18_u1_positives"
case "$MODE" in
  train)
    read -r V LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp18 ${TAG[$V]} fixed $LAM s$S on $(hostname)"
    python $E/train.py --exp exp18 --arm fixed --lam "$LAM" --seed "$S" --u1-loss ${VAR[$V]} ;;
  probe)
    read -r V LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    N="exp18_fixed_${TAG[$V]}_${LAM}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp18 --ckpt "$CK/$N" --which best --date "$EXP18_DATE" ;;
  summary)
    EX=(U1_t01=exp13_fixed_shapeneg_U1 C_t01=exp13_fixed_shapeneg_C)
    LAB=(t03 t1 nn05 nn1)
    for v in 0 1 2 3; do EX+=("U1_${LAB[$v]}=exp18_fixed_${TAG[$v]}_U1" "C_${LAB[$v]}=exp18_fixed_${TAG[$v]}_C"); done
    python steer_v2/exp12_u1_objective/diagnose_u1.py --exp exp18 --date "$EXP18_DATE" --ckpts "$CK" --arms fixed_U1 fixed_C --extra "${EX[@]}"
    python steer_v2/exp13_u1_hard_negatives/analyze_hardneg.py --exp18 \
      --variants t01=exp13_fixed_shapeneg t03=exp18_fixed_shapeneg_t0.3 t1=exp18_fixed_shapeneg_t1 nn05=exp18_fixed_nnpos_a0.5 nn1=exp18_fixed_nnpos_a1 \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp13_u1_hard_negatives/${EXP13_DATE}_probes" "$O/${EXP18_DATE}_probes" \
      --diag "$O/${EXP18_DATE}_diagnosis" --ckpts "$CK" --out "$O/${EXP18_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
