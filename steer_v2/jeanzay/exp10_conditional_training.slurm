#!/bin/bash
# STEER V2 Exp10: conditional-training diagnosis. Submitted by submit_exp10.sh, never by hand.
#   MODE=train    array 0..2 : cond, regime stoch (one sampled preference per step), 512/256, seeds 42-44
#   MODE=probe    array 0..5 : task i probes run i/2 at best (even) / final (odd), Exp09 protocol -> exp10 probes
#   MODE=audit    single     : gradient audit of the stochastic checkpoints (grad_audit.py, same fixed batches)
#   MODE=summary  single     : analyze_regimes.py; A / fixed / off from the Exp09 re-probe (REF_PROBES)
#SBATCH --job-name=v2_exp10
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
E=steer_v2/exp08_steer_preference
X=steer_v2/exp10_conditional_training
SEEDS=(42 43 44)
CK="$STEER_V2_OUT/checkpoints"
case "$MODE" in
  train)
    S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
    echo "train cond stoch s$S on $(hostname)"
    python $E/train.py --exp exp10 --arm cond --regime stoch --seed "$S" ;;
  probe)
    S=${SEEDS[$((SLURM_ARRAY_TASK_ID / 2))]}
    W=$([ $((SLURM_ARRAY_TASK_ID % 2)) = 0 ] && echo best || echo final)
    [ -f "$CK/exp10_cond_stoch_s$S/config.json" ] || { echo "SKIP: exp10_cond_stoch_s$S has no config.json"; exit 0; }
    python $E/probe.py --exp exp10 --ckpt "$CK/exp10_cond_stoch_s$S" --which "$W" --date "$EXP10_DATE" ;;
  audit)
    python $X/grad_audit.py --ckpts "$CK/exp10_cond_stoch_s42" "$CK/exp10_cond_stoch_s43" "$CK/exp10_cond_stoch_s44" \
      --init-seeds --n-batches 4 --date "${EXP10_DATE}_stoch" ;;
  summary)
    python $X/analyze_regimes.py --probes "$STEER_V2_OUT/exp09_training_capacity/${REF_PROBES}_probes" "$STEER_V2_OUT/exp10_conditional_training_diagnosis/${EXP10_DATE}_probes" \
      --ckpts "$CK" --out "$STEER_V2_OUT/exp10_conditional_training_diagnosis/${EXP10_DATE}_summary" ;;
  *) echo "MODE must be train|probe|audit|summary"; exit 1 ;;
esac
