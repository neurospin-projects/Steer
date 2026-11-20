#!/bin/bash
#SBATCH --job-name=prism_baseline
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A miu@h100

# ── Usage ──────────────────────────────────────────────────────────────────
#   sbatch launch_baselines_jeanzay.slurm <method> [scope] [rank_ratio] [epochs] [batch_size] [seed] [factorcl_head_norm] [grad_clip]
#   sbatch launch_baselines_jeanzay.slurm gmc                          # last_stage, rr=0.15, 20ep, bs=16 (defaults)
#   sbatch launch_baselines_jeanzay.slurm factorcl last_stage 0.15 20
#   PRISM_NEURO_SIDE=left sbatch launch_baselines_jeanzay.slurm comm   # left-side region
#
# method is the only required arg -- one of gmc/comm/clip/cross_self/factorcl.
# scope/rank_ratio default to the SAME values as launch_jeanzay.slurm's own
# defaults (last_stage, 0.15) -- pass whatever PRISM config you're comparing
# against so adapter capacity stays matched, not just architecture.
# alpha_champo/alpha_alma are NOT exposed here (fixed at 4 / 0.25, matching
# PRISM's own defaults) since baselines have no lambda-conditioned branch for
# alpha to differentially damp -- LoRA here is a single fixed 0.5/0.5 blend,
# so there's no R-vs-U asymmetry to compensate for the way PRISM's alpha
# split does. Edit this script directly if that turns out to matter.

module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0

nvidia-smi
lscpu
free -h
set -x

CODE_ROOT=/lustre/fsn1/projects/rech/miu/ulq59dy
DATA_ROOT=/lustre/fswork/projects/rech/miu/ulq59dy/prism_neuro
CHAMPO_SRC=/lustre/fswork/projects/rech/miu/commun/Input/UkBioBank40/crops/2mm/S.C.-sylv./mask

SIDE="${PRISM_NEURO_SIDE:-right}"
export PRISM_NEURO_SIDE="$SIDE"
if [ "$SIDE" = "left" ]; then
  _PREFIX=L
  export PRISM_NEURO_CHAMPO_CKPT="$DATA_ROOT/champollion_ckpt_left/best_model_weights.pt"
  export PRISM_NEURO_ALMA_CKPT="$DATA_ROOT/alma_ckpt_left/ConvNet_final.ckpt"
  export PRISM_NEURO_ALMA_CROP_DIR="$DATA_ROOT/alma_crops_left/WholeBrain"
else
  _PREFIX=R
  export PRISM_NEURO_CHAMPO_CKPT="$DATA_ROOT/champollion_ckpt/best_model_weights.pt"
  export PRISM_NEURO_ALMA_CKPT="$DATA_ROOT/alma_ckpt/ConvNet_final.ckpt"
  export PRISM_NEURO_ALMA_CROP_DIR="$DATA_ROOT/alma_crops/WholeBrain"
fi
export PRISM_NEURO_CHAMPO_SUBJECT_CSV="$CHAMPO_SRC/${_PREFIX}skeleton_subject.csv"

cd "$CODE_ROOT/prism_neuro"

METHOD="${1:?usage: sbatch launch_baselines_jeanzay.slurm <gmc|comm|clip|cross_self|factorcl> [scope] [rank_ratio] [epochs] [batch_size] [seed]}"
SCOPE="${2:-last_stage}"
RANK_RATIO="${3:-0.15}"
EPOCHS="${4:-20}"
BATCH_SIZE="${5:-16}"
SEED="${6:-42}"  # train_baselines_neuro.py --seed; every baseline run before 2026-09-24 was seed 42 only
HEAD_NORM="${7:-1}"  # factorcl only: 0 = raw heads as in official FactorCL (output goes under <method>_nonorm)
GRAD_CLIP="${8:-1.0}"  # 0 disables
RUN_DATE="$(date +%Y-%m-%d)"
RUN_LEAF="${RUN_DATE}_job${SLURM_JOB_ID}"
SEED_SEG=""
DIR_METHOD="$METHOD"
TAG="${TAG:-}"  # env: variant label -> output under <method>_<TAG>; EXTRA_ARGS (env) is appended verbatim to train_baselines_neuro.py
[ "$METHOD" = "factorcl" ] && [ "$HEAD_NORM" = "0" ] && DIR_METHOD="factorcl_nonorm"
[ -n "$TAG" ] && DIR_METHOD="${METHOD}_${TAG}"
[ "$SEED" != "42" ] && SEED_SEG="/seed${SEED}"

if [ "$SIDE" = "left" ]; then
  SAVE_DIR="$CODE_ROOT/Output_prism_baselines/sc_left/$DIR_METHOD/$SCOPE/rr${RANK_RATIO}${SEED_SEG}/$RUN_LEAF"
else
  SAVE_DIR="$CODE_ROOT/Output_prism_baselines/$DIR_METHOD/$SCOPE/rr${RANK_RATIO}${SEED_SEG}/$RUN_LEAF"
fi

python3 train_baselines_neuro.py \
  --method "$METHOD" \
  --scope "$SCOPE" \
  --rank_ratio "$RANK_RATIO" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --seed "$SEED" \
  --factorcl_head_norm "$HEAD_NORM" \
  --grad_clip "$GRAD_CLIP" \
  --tag "$TAG" \
  --num_workers "$SLURM_CPUS_PER_TASK" \
  --device cuda \
  --save_dir "$SAVE_DIR" \
  $EXTRA_ARGS
