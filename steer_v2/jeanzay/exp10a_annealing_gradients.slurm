#!/bin/bash
# STEER V2 Exp10a: preference schedule and gradient diagnostics. Submitted by submit_exp10a.sh, never by hand.
#   MODE=train    array 0..8  : cond 512/256, schedule steer|fixed|palora x seeds 42-44, with --diag (gradient milestones)
#   MODE=probe    array 0..17 : task i probes run i/2 at best (even) / final (odd), probe.py --exp exp10a (vertices,
#                               centroid, mixed points and the three preference paths; encoder h + fused heads `none`)
#   MODE=summary  single      : analyze_schedules.py; Exp08 cond / fixed / off references from the Exp09 re-probe (REF_PROBES)
#SBATCH --job-name=v2_exp10a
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
for sch in steer fixed palora; do for s in 42 43 44; do RUNS+=("$sch $s"); done; done
CK="$STEER_V2_OUT/checkpoints"
case "$MODE" in
  train)
    read -r SCH S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train cond schedule $SCH s$S on $(hostname)"
    python $E/train.py --exp exp10a --arm cond --schedule "$SCH" --seed "$S" --diag ;;
  probe)
    read -r SCH S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 2))]}"
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    N="exp10a_cond_${SCH}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python $E/probe.py --exp exp10a --ckpt "$CK/$N" --which "$W" --date "$EXP10A_DATE" ;;
  summary)
    python steer_v2/exp10a_annealing_gradients/analyze_schedules.py \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp10a_annealing_gradients/${EXP10A_DATE}_probes" \
      --ckpts "$CK" --out "$STEER_V2_OUT/exp10a_annealing_gradients/${EXP10A_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
