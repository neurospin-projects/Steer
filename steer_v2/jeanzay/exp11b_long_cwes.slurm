#!/bin/bash
# STEER V2 Exp11b: 200-epoch conv-adapter runs with component-wise early stopping. Submitted by submit_exp11b.sh.
#   MODE=train    array 0..5  : B_late_e200 | B_all_e200 x seeds 42-44 (PaLoRA schedule, --epochs 200 --cwes --diag)
#   MODE=probe    array 0..17 : task i probes run i/3 at cwes / best / final (i%3), probe.py --exp exp11
#   MODE=summary  single      : analyze_long.py (references: Exp09 / Exp10a / Exp11 probes)
#SBATCH --job-name=v2_exp11b
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=05:00:00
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
declare -A ARGS=([B_late_e200]="--placement late" [B_all_e200]="--placement all")
RUNS=()
for v in B_late_e200 B_all_e200; do for s in 42 43 44; do RUNS+=("$v $s"); done; done
CK="$STEER_V2_OUT/checkpoints"
case "$MODE" in
  train)
    read -r V S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp11 $V s$S on $(hostname)"
    python $E/train.py --exp exp11 --arm cond --schedule palora --diag --cwes --epochs 200 --variant "$V" --seed "$S" ${ARGS[$V]} ;;
  probe)
    read -r V S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 3))]}"
    W=(cwes best final); W=${W[$((SLURM_ARRAY_TASK_ID % 3))]}
    N="exp11_cond_${V}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp11 --ckpt "$CK/$N" --which "$W" --date "$EXP11B_DATE" ;;
  summary)
    X="$STEER_V2_OUT/exp11_adapter_placement"
    python steer_v2/exp11_adapter_placement/analyze_long.py \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp10a_annealing_gradients/${EXP10A_PROBES}_probes" \
               "$X/${EXP11_PROBES}_probes" "$X/${EXP11B_DATE}_probes" \
      --ckpts "$CK" --out "$X/${EXP11B_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
