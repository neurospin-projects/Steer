#!/bin/bash
#SBATCH --job-name=mb_XX_DATASET_apXX_APPROACH_XX_METHOD_XX_FILM_XX_TAG_sXX_SEED
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=XX_TIME
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/mb_XX_DATASET_apXX_APPROACH_XX_METHOD_XX_FILM_XX_TAG_sXX_SEED_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/mb_XX_DATASET_apXX_APPROACH_XX_METHOD_XX_FILM_XX_TAG_sXX_SEED_%j.err

set -e
set -x

module purge

DATASET="XX_DATASET"
APPROACH=XX_APPROACH
METHOD="XX_METHOD"
LAM_DIST="XX_LAM_DIST"
SEED=XX_SEED
FILM="XX_FILM"
HEAD_LR_MULT="XX_HEAD_LR_MULT"
LORA_BRANCHES=XX_LORA_BRANCHES
LORA_LR_MULT_T=XX_LORA_LR_MULT_T
LORA_LAYERS=XX_LORA_LAYERS
LORA_RANK=XX_LORA_RANK
# Adapter LR multiplier. Guarded: the other launchers that share this template
# never substitute the placeholder, and 10 is the trainer's historical default,
# so an unsubstituted run is identical to one from before this line existed.
LORA_LR_MULT=XX_LORA_LR_MULT
[ "${LORA_LR_MULT#XX_}" != "$LORA_LR_MULT" ] && LORA_LR_MULT=10
VAR_REG_WEIGHT=XX_VAR_REG_WEIGHT
CURVE_REG_WEIGHT=XX_CURVE_REG_WEIGHT
ORTH_REG_WEIGHT=XX_ORTH_REG_WEIGHT
PROJ_PRENORM=XX_PROJ_PRENORM
PROJ_DIM=XX_PROJ_DIM
CLIP_LOGIT_SCALE=XX_CLIP_LOGIT_SCALE
FACTORCL_OFFICIAL=XX_FACTORCL_OFFICIAL
LOSS_W=XX_LOSS_W
CLUB_ITERS=XX_CLUB_ITERS
CRITIC_LR_MULT=XX_CRITIC_LR_MULT
LAM_CLUB=XX_LAM_CLUB
PREFS_PER_BATCH=XX_PREFS_PER_BATCH
ANNEAL_MODE=XX_ANNEAL_MODE
FUSION_HIDDEN=XX_FUSION_HIDDEN
FUSION_OUT=XX_FUSION_OUT
ENC_WIDTH=XX_ENC_WIDTH
WARMUP_EPOCHS=XX_WARMUP_EPOCHS
LR=XX_LR
WEIGHT_DECAY=XX_WD
ARCH="XX_ARCH"

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
OUT_DIR="$SCRATCH/Output/multibench/${DATASET}/approach${APPROACH}/XX_OUT_NAME"

mkdir -p "$SCRATCH/Output/logs"
mkdir -p "$OUT_DIR"

source "$SCRATCH/env_jeanzay/bin/activate"

cd "$SCRATCH_ROOT"

# 0 = not set: fall through to the trainer default rather than forcing a size
PD_FLAG=""
[ "$PROJ_DIM" != "0" ] && PD_FLAG="--proj_dim $PROJ_DIM"
# factorcl CLUB-critic diagnostics. 1 / 1.0 == the official setup.
[ "$CLIP_LOGIT_SCALE" = "1" ]  && PD_FLAG="$PD_FLAG --clip_logit_scale"
[ "$FACTORCL_OFFICIAL" = "1" ] && PD_FLAG="$PD_FLAG --factorcl_official"
[ "$LOSS_W" != "none" ]       && PD_FLAG="$PD_FLAG --loss_w $LOSS_W"
[ "$CLUB_ITERS" != "1" ]      && PD_FLAG="$PD_FLAG --club_iters $CLUB_ITERS"
[ "$CRITIC_LR_MULT" != "1.0" ] && PD_FLAG="$PD_FLAG --critic_lr_mult $CRITIC_LR_MULT"
[ "$ENC_WIDTH" != "0" ] && PD_FLAG="$PD_FLAG --enc_width $ENC_WIDTH"
# gmc/comm head-capacity control (0 = original single-Linear fusion head)
# -1 sentinel = flag not given (0 is a MEANINGFUL value here: the ablation)
[ "$LAM_CLUB" != "-1" ] && PD_FLAG="$PD_FLAG --lam_club $LAM_CLUB"
# M target preferences per minibatch (balanced cycle); 0 = all 15
[ "$PREFS_PER_BATCH" != "0" ] && PD_FLAG="$PD_FLAG --prefs_per_batch $PREFS_PER_BATCH"
[ "$ANNEAL_MODE" != "power" ] && PD_FLAG="$PD_FLAG --anneal_mode $ANNEAL_MODE"
[ "$FUSION_HIDDEN" != "0" ] && PD_FLAG="$PD_FLAG --fusion_hidden $FUSION_HIDDEN"
[ "$FUSION_OUT" != "0" ]    && PD_FLAG="$PD_FLAG --fusion_out $FUSION_OUT"

python pareto_ssl/multibench/benchmark_multibench.py \
    $PD_FLAG \
    --approach      $APPROACH \
    --method        $METHOD \
    --dataset       $DATASET \
    --lam_dist      $LAM_DIST \
    --film_mode     $FILM \
    --head_lr_mult  $HEAD_LR_MULT \
    --lora_branches $LORA_BRANCHES \
    --lora_lr_mult_t $LORA_LR_MULT_T \
    --var_reg_weight $VAR_REG_WEIGHT \
    --curve_reg_weight $CURVE_REG_WEIGHT \
    --orth_reg_weight $ORTH_REG_WEIGHT \
    --lora_layers   $LORA_LAYERS \
    --lora_rank     $LORA_RANK \
    --lora_lr_mult  $LORA_LR_MULT \
    $PROJ_PRENORM \
    --warmup_epochs $WARMUP_EPOCHS \
    --lr            $LR \
    --weight_decay  $WEIGHT_DECAY \
    --arch          $ARCH \
    --out_dir       "$OUT_DIR" \
    --epochs        100 \
    --batch_size    128 \
    --seed          $SEED \
    --device        cuda

# ── Probe in the SAME job (like the trifeature benchmark) ────────────────────
# Skipped when PROBE_MODE is "none", or when the placeholder was never
# substituted (older launchers that don't know about XX_PROBE_MODE).
PROBE_MODE="XX_PROBE_MODE"
PROBE_NAME="XX_PROBE_NAME"
DEV=cuda
if [ "$PROBE_MODE" != "none" ] && [ "${PROBE_MODE#XX_}" = "$PROBE_MODE" ]; then
    PROBE_OUT_DIR="$SCRATCH/Output/probe/multibench/${DATASET}/approach${APPROACH}/${PROBE_NAME}"
    mkdir -p "$PROBE_OUT_DIR"
    python pareto_ssl/multibench/probe.py \
        --enc_dir   "$OUT_DIR" \
        --dataset   $DATASET \
        --approach  $APPROACH \
        --film_mode $FILM \
        --mode      $PROBE_MODE \
        --modality  both \
        --out_dir   "$PROBE_OUT_DIR" \
        --device    $DEV
    echo "TRAIN+PROBE DONE -> $PROBE_OUT_DIR"
else
    echo "Probe skipped (PROBE_MODE=$PROBE_MODE)"
fi
