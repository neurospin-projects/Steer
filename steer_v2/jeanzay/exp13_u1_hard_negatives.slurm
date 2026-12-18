#!/bin/bash
# STEER V2 Exp13: shape-weighted negatives for the U1 objective, fixed-preference models. Submitted by submit_exp13.sh.
#   MODE=train    array 0..5  : fixed U1 | fixed C x seeds 42-44, --u1-loss shapeneg (original-loss models = Exp08 fixed U1 / C)
#   MODE=probe    array 0..11 : task i probes run i/2 at best (even) / final (odd), probe.py --exp exp13 (Exp09 protocol)
#   MODE=summary  single      : diagnose_u1.py (Exp13 + Exp08 fixed U1 / C) then analyze_hardneg.py
#SBATCH --job-name=v2_exp13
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
X=steer_v2/exp13_u1_hard_negatives
RUNS=()
for l in U1 C; do for s in 42 43 44; do RUNS+=("$l $s"); done; done
CK="$STEER_V2_OUT/checkpoints"
case "$MODE" in
  train)
    read -r LAM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp13 fixed $LAM shapeneg s$S on $(hostname)"
    python $E/train.py --exp exp13 --arm fixed --lam "$LAM" --u1-loss shapeneg --seed "$S" ;;
  probe)
    read -r LAM S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 2))]}"
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    N="exp13_fixed_shapeneg_${LAM}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp13 --ckpt "$CK/$N" --which "$W" --date "$EXP13_DATE" ;;
  summary)
    O="$STEER_V2_OUT/exp13_u1_hard_negatives"
    python steer_v2/exp12_u1_objective/diagnose_u1.py --exp exp13 --date "$EXP13_DATE" --ckpts "$CK" --arms fixed_U1 fixed_C \
      --extra U1_shape=exp13_fixed_shapeneg_U1 C_shape=exp13_fixed_shapeneg_C
    python $X/analyze_hardneg.py --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$O/${EXP13_DATE}_probes" \
      --diag "$O/${EXP13_DATE}_diagnosis" --ckpts "$CK" --out "$O/${EXP13_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
