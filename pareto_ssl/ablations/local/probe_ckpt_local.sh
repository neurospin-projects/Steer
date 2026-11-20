#!/bin/bash
# probe_ckpt.slurm, with the SLURM removed. Runs one probe.py invocation on the
# local GPU instead of submitting it, so the 2x2 ablation can be finished on
# /neurospin while Jean-Zay is unavailable.
#
# Every flag below is copied from pareto_ssl/multibench/jeanzay/probe_ckpt.slurm.
# The only differences are mechanical:
#   * no #SBATCH header, no `module purge`
#   * the interpreter is $PY (this repo's general_env) instead of
#     $SCRATCH/env_jeanzay/bin/activate
#   * paths default to the local mirror, not $SCRATCH
# The probe itself therefore receives an IDENTICAL command line, which is what
# makes the local numbers comparable to the ones already on disk.
#
# The mid-training train_meta.json synthesis from the SLURM version is deliberately
# NOT carried over: the 2x2 probes only ever read finished runs, and the gate in
# ablation_2x2_local.sh already refuses a directory without train_meta.json.
#
# Usage
#   ENC_DIR=<abs path> OUT_DIR=<abs path> DATASET=humor READOUT=dim \
#     bash pareto_ssl/ablations/local/probe_ckpt_local.sh
set -e

PROG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${PY:-$PROG/general_env/bin/python}"

: "${ENC_DIR:?set ENC_DIR to the checkpoint directory to probe}"
DATASET="${DATASET:-mosei}"
APPROACH="${APPROACH:-5}"
MODE="${MODE:-validation}"
FILM="${FILM:-}"
PROJ_DIM="${PROJ_DIM:-64}"
ENC_DIM="${ENC_DIM:-40}"
BATCH_SIZE="${BATCH_SIZE:-64}"
READOUT="${READOUT:-amp}"
SCALER="${SCALER:-standard}"
TUNE_C="${TUNE_C:-0}"
WIDE_C="${WIDE_C:-0}"
PCA_SHARED="${PCA_SHARED:-0}"
PROBE_FIT="${PROBE_FIT:-valid}"
TASK="${TASK:-}"
FIXED_LAM="${FIXED_LAM:-}"
OUT_DIR="${OUT_DIR:-}"
PROBE_SCRIPT="${PROBE_SCRIPT:-pareto_ssl/multibench/probe.py}"
# Dump the exact representation the probe scores, for offline analysis.
# Only run_fixed honours it (probe.py:1652), so this needs MODE=fixed.
SAVE_Z="${SAVE_Z:-}"
DEVICE="${DEVICE:-cuda}"

# One probe is not a parallel workload -- the encoder is 40-d and the logistic
# regression is small. Capping the BLAS pool keeps N of these from fighting over
# all 96 cores; ablation_2x2_local.sh sets this per worker.
export OMP_NUM_THREADS="${THREADS:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

cd "$PROG"

FILM_FLAG=""
[ -n "$FILM" ] && FILM_FLAG="--film_mode $FILM"

echo "=== PROBE LOCAL: $ENC_DIR  dataset=$DATASET readout=$READOUT fit=$PROBE_FIT lam=${FIXED_LAM:-argmax} ==="

"$PY" "$PROBE_SCRIPT" \
    --enc_dir "$ENC_DIR" \
    ${OUT_DIR:+--out_dir "$OUT_DIR"} \
    $FILM_FLAG \
    --dataset "$DATASET" \
    --approach "$APPROACH" \
    --mode "$MODE" \
    --proj_dim "$PROJ_DIM" \
    --enc_dim "$ENC_DIM" \
    --batch_size "$BATCH_SIZE" \
    --readout "$READOUT" \
    --scaler "$SCALER" \
    $([ "$TUNE_C" = "1" ] && echo --tune_c) \
    $([ "$WIDE_C" = "1" ] && echo --wide_c) \
    $([ "$PCA_SHARED" = "1" ] && echo --pca_shared) \
    ${FIXED_LAM:+--fixed_lam "$FIXED_LAM"} \
    ${SAVE_Z:+--save_z "$SAVE_Z"} \
    --probe_fit "$PROBE_FIT" \
    ${TASK:+--task "$TASK"} \
    --device "$DEVICE"

echo "PROBE LOCAL DONE -> ${OUT_DIR:-$ENC_DIR}"
