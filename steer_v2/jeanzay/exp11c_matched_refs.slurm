#!/bin/bash
# STEER V2 Exp11c: training-matched references (200 epochs, component-wise early stopping). Submitted by submit_exp11c.sh.
#   MODE=train    array 0..5  : fixed U2 | preference-off x seeds 42-44, --exp exp11 --epochs 200 --cwes --variant e200
#   MODE=probe    array 0..11 : task i probes run i/2 at cwes (even) / final (odd), probe.py --exp exp11
#   MODE=summary  single      : analyze_matched.py (B_late / B_all e200 from the Exp11b probes)
#SBATCH --job-name=v2_exp11c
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
RUNS=()
for arm in fixed off; do for s in 42 43 44; do RUNS+=("$arm $s"); done; done
CK="$STEER_V2_OUT/checkpoints"
case "$MODE" in
  train)
    read -r ARM S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp11 $ARM e200 s$S on $(hostname)"
    if [ "$ARM" = fixed ]; then python $E/train.py --exp exp11 --arm fixed --lam U2 --epochs 200 --cwes --variant e200 --seed "$S"
    else python $E/train.py --exp exp11 --arm off --epochs 200 --cwes --variant e200 --seed "$S"; fi ;;
  probe)
    read -r ARM S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 2))]}"
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo cwes || echo final)
    N=$([ "$ARM" = fixed ] && echo "exp11_fixed_e200_U2_s$S" || echo "exp11_off_e200_s$S")
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp11 --ckpt "$CK/$N" --which "$W" --date "$EXP11C_DATE" ;;
  summary)
    X="$STEER_V2_OUT/exp11_adapter_placement"
    python steer_v2/exp11_adapter_placement/analyze_matched.py \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$X/${EXP11B_PROBES}_probes" "$X/${EXP11C_DATE}_probes" \
      --out "$X/${EXP11C_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
