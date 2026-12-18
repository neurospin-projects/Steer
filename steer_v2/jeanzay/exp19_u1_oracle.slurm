#!/bin/bash
# STEER V2 Exp19: ORACLE diagnostic -- the Exp18 cross-shape positive term with label-chosen partners (same U1, different R).
# Upper bound only (labels in training). Submitted by submit_exp19.sh.
#   MODE=train    array 0..11 : oracle A = 0.5 | 1.0  x  fixed U1 | fixed C  x  seeds 42-44
#   MODE=probe    array 0..11 : best checkpoint, probe.py --exp exp19 (Exp09 protocol, both test sets)
#   MODE=summary  single      : diagnose_u1.py (Exp08 fixed U1 / C, Exp18 nnpos A = 0.5 / 1, oracle) then analyze_hardneg.py --exp19
#SBATCH --job-name=v2_exp19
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
AS=(0.5 1.0); TAG=(oracle_a0.5 oracle_a1)
RUNS=()
for v in 0 1; do for l in U1 C; do for s in 42 43 44; do RUNS+=("$v $l $s"); done; done; done
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp19_u1_oracle_positives"
case "$MODE" in
  train)
    read -r V LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp19 ${TAG[$V]} fixed $LAM s$S on $(hostname)"
    python $E/train.py --exp exp19 --arm fixed --lam "$LAM" --seed "$S" --u1-loss oracle --nn-weight "${AS[$V]}" ;;
  probe)
    read -r V LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    N="exp19_fixed_${TAG[$V]}_${LAM}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp19 --ckpt "$CK/$N" --which best --date "$EXP19_DATE" ;;
  summary)
    python steer_v2/exp12_u1_objective/diagnose_u1.py --exp exp19 --date "$EXP19_DATE" --ckpts "$CK" --arms fixed_U1 fixed_C \
      --extra U1_nn05=exp18_fixed_nnpos_a0.5_U1 C_nn05=exp18_fixed_nnpos_a0.5_C U1_nn1=exp18_fixed_nnpos_a1_U1 C_nn1=exp18_fixed_nnpos_a1_C \
              U1_or05=exp19_fixed_oracle_a0.5_U1 C_or05=exp19_fixed_oracle_a0.5_C U1_or1=exp19_fixed_oracle_a1_U1 C_or1=exp19_fixed_oracle_a1_C
    python steer_v2/exp13_u1_hard_negatives/analyze_hardneg.py --exp19 \
      --variants nn05=exp18_fixed_nnpos_a0.5 nn1=exp18_fixed_nnpos_a1 or05=exp19_fixed_oracle_a0.5 or1=exp19_fixed_oracle_a1 \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp18_u1_positives/${EXP18_DATE}_probes" "$O/${EXP19_DATE}_probes" \
      --diag "$O/${EXP19_DATE}_diagnosis" --ckpts "$CK" --out "$O/${EXP19_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
