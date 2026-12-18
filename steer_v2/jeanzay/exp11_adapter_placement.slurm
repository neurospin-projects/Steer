#!/bin/bash
# STEER V2 Exp11: adapter placement and strength (PaLoRA schedule throughout). Submitted by submit_exp11.sh, never by hand.
#   MODE=train    array 0..11 : B_late | B_all | D_all | C_all x seeds 42-44, cond 512/256, --diag
#   MODE=probe    array 0..23 : task i probes run i/2 at best (even) / final (odd), probe.py --exp exp11 (Exp10a path protocol)
#   MODE=summary  single      : analyze_placement.py (A = Exp10a PaLoRA runs; references from Exp09 / Exp10a probes)
#SBATCH --job-name=v2_exp11
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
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
declare -A ARGS=(
  [B_late]="--placement late"
  [B_all]="--placement all"
  [D_all]="--placement all --lora-alpha 1 --lora-lr-mult 3"
  [C_all]="--placement all --lora-alpha 1 --lora-lr-mult 3 --adapter-init palora --pref-agg sum")
RUNS=()
for v in B_late B_all D_all C_all; do for s in 42 43 44; do RUNS+=("$v $s"); done; done
CK="$STEER_V2_OUT/checkpoints"
case "$MODE" in
  train)
    read -r V S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp11 $V s$S (${ARGS[$V]}) on $(hostname)"
    python $E/train.py --exp exp11 --arm cond --schedule palora --diag --variant "$V" --seed "$S" ${ARGS[$V]} ;;
  probe)
    read -r V S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 2))]}"
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    N="exp11_cond_${V}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp11 --ckpt "$CK/$N" --which "$W" --date "$EXP11_DATE" ;;
  summary)
    python steer_v2/exp11_adapter_placement/analyze_placement.py \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp10a_annealing_gradients/${EXP10A_PROBES}_probes" \
               "$STEER_V2_OUT/exp11_adapter_placement/${EXP11_DATE}_probes" \
      --ckpts "$CK" --out "$STEER_V2_OUT/exp11_adapter_placement/${EXP11_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
