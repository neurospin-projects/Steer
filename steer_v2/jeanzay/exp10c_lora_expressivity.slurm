#!/bin/bash
# STEER V2 Exp10c: LoRA-expressivity test at a vertex (default U2). Submitted by submit_exp10c.sh, never by hand.
#   MODE=train    array 0..8  : from exp08_cond_s<seed> (best), train lora | lora_heads | all at VERTEX x seeds 42-44
#   MODE=probe    array 0..17 : task i probes run i/2 at best (even) / final (odd), probe.py --exp exp10c (Exp09 protocol)
#   MODE=summary  single      : analyze_expressivity.py; start / specialist rows from the Exp09 re-probe (REF_PROBES)
#   Rerun (submit_exp10c_lr1.sh): TRAINS="lora lora_heads" LR_MULT=1 -> runs exp10c_<V>_<train>_lr1_s<seed>; the summary
#   adds the first run's probes (PREV_PROBES) and decides on lora_lr1 (declared change, same thresholds).
#SBATCH --job-name=v2_exp10c
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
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
X=steer_v2/exp10c_lora_expressivity
V="${VERTEX:-U2}"
LR_MULT="${LR_MULT:-10}"
SFX=$([ "$LR_MULT" = 10 ] && echo "" || echo "_lr$LR_MULT")
RUNS=()
for tr in ${TRAINS:-lora lora_heads all}; do for s in 42 43 44; do RUNS+=("$tr $s"); done; done
CK="$STEER_V2_OUT/checkpoints"
case "$MODE" in
  train)
    read -r TR S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "finetune $TR at $V from exp08_cond_s$S on $(hostname)"
    python $X/finetune_vertex.py --start "$CK/exp08_cond_s$S" --vertex "$V" --train "$TR" --seed "$S" --lora-lr-mult "$LR_MULT" ;;
  probe)
    read -r TR S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 2))]}"
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    N="exp10c_${V}_${TR}${SFX}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    python steer_v2/exp08_steer_preference/probe.py --exp exp10c --ckpt "$CK/$N" --which "$W" --date "$EXP10C_DATE" ;;
  summary)
    EXTRA=(); [ -n "$PREV_PROBES" ] && EXTRA=("$STEER_V2_OUT/exp10c_lora_expressivity/${PREV_PROBES}_probes")
    python $X/analyze_expressivity.py --vertex "$V" ${VARIANTS:+--variants $VARIANTS} ${PRIMARY:+--primary $PRIMARY} \
      --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "${EXTRA[@]}" "$STEER_V2_OUT/exp10c_lora_expressivity/${EXP10C_DATE}_probes" \
      --ckpts "$CK" --out "$STEER_V2_OUT/exp10c_lora_expressivity/${EXP10C_DATE}_summary" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
