#!/bin/bash
#SBATCH --job-name=probe_mb_XX_DATASET_apXX_APPROACH_XX_METHOD_XX_FILM_XX_LORA_TAG_XX_TAG_XX_MODE_sXX_SEED
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/probe_mb_XX_DATASET_apXX_APPROACH_XX_METHOD_XX_FILM_XX_LORA_TAG_XX_TAG_XX_MODE_sXX_SEED_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/probe_mb_XX_DATASET_apXX_APPROACH_XX_METHOD_XX_FILM_XX_LORA_TAG_XX_TAG_XX_MODE_sXX_SEED_%j.err

set -e
set -x

module purge

DATASET="XX_DATASET"
APPROACH=XX_APPROACH
METHOD="XX_METHOD"
SEED=XX_SEED
MODE="XX_MODE"
FILM="XX_FILM"
TAG="XX_TAG"
LORA_TAG="XX_LORA_TAG"
MODALITY="XX_MODALITY"
ENC_SOURCE_APPROACH="XX_ENC_SOURCE_APPROACH"
ARCH_SUFFIX="XX_ARCH_SUFFIX"
LL_SUFFIX="XX_LL_SUFFIX"
# Widened logistic-C grid. The default [0.01, 0.1, 1, 10] saturates at its ceiling
# on most runs, and NOT uniformly across methods -- on avmnist PRISM hit the edge on
# 4/5 seeds while FactorCL hit it on 0/5, so the narrow grid under-tunes some methods
# and not others and the comparison is not like-for-like. WIDE_C=1 -> 1e-3 .. 1e4.
WIDE_C="${WIDE_C:-XX_WIDE_C}"
C_FLAG=""
WIDEC_SUFFIX=""
[ "$WIDE_C" = "1" ] && { C_FLAG="--wide_c"; WIDEC_SUFFIX="_widec"; }
# SAVE_Z_DIR set -> also dump the probed representations there for offline analysis
SAVE_Z_DIR="${SAVE_Z_DIR:-}"
PROBE_FIT="${PROBE_FIT:-valid}"   # valid | train | trainval

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
TRAIN_OUT_DIR="$SCRATCH/Output/multibench/${DATASET}/approach${APPROACH}/${METHOD}_film${FILM}${LORA_TAG}_${TAG}_seed${SEED}${LL_SUFFIX}${ARCH_SUFFIX}"
# Optional output isolation: a NEW study can be sent somewhere else instead of the
# shared probe tree, so it cannot overwrite results an earlier study wrote under the
# same run name + protocol sub-dir. Default is the historical location.
PROBE_ROOT="${PROBE_ROOT:-$SCRATCH/Output/probe}"
PROBE_OUT_DIR="$PROBE_ROOT/multibench/${DATASET}/approach${APPROACH}/${METHOD}_film${FILM}${LORA_TAG}_${TAG}_${MODE}_seed${SEED}${LL_SUFFIX}${ARCH_SUFFIX}${WIDEC_SUFFIX}"
ENC_SRC_DIR="$SCRATCH/Output/multibench/${DATASET}/approach${ENC_SOURCE_APPROACH}/${METHOD}_film${FILM}${LORA_TAG}_${TAG}_seed${SEED}${LL_SUFFIX}${ARCH_SUFFIX}"

mkdir -p "$SCRATCH/Output/logs"
mkdir -p "$PROBE_OUT_DIR"

source "$SCRATCH/env_jeanzay/bin/activate"

cd "$SCRATCH_ROOT"

if [ "$APPROACH" -eq 3 ]; then
    python pareto_ssl/multibench/probe.py \
        --enc_dir     "$TRAIN_OUT_DIR" \
        --dataset     $DATASET \
        --approach    $APPROACH \
        --film_mode   $FILM \
        --mode        $MODE \
        --modality    $MODALITY \
        --out_dir     "$PROBE_OUT_DIR" \
        --enc_ckpt_v  "${ENC_SRC_DIR}/enc_v.pth" \
        --enc_ckpt_t  "${ENC_SRC_DIR}/enc_t.pth" \
        $C_FLAG \
        --device      cuda
else
    python pareto_ssl/multibench/probe.py \
        --enc_dir   "$TRAIN_OUT_DIR" \
        --dataset   $DATASET \
        --approach  $APPROACH \
        --film_mode $FILM \
        --mode      $MODE \
        --modality  $MODALITY \
        --out_dir   "$PROBE_OUT_DIR" \
        $C_FLAG \
        --probe_fit "$PROBE_FIT" \
        ${SAVE_Z_DIR:+--save_z "$SAVE_Z_DIR/${METHOD}_film${FILM}${LORA_TAG}_${TAG}_${MODE}_seed${SEED}.npz"} \
        --device    cuda
fi
