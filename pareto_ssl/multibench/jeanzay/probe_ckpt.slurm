#!/bin/bash
# Probe an ARBITRARY checkpoint directory — including a mid-training
# checkpoints/epXXXX/ snapshot, which the normal launcher cannot reach because it
# derives enc_dir from the run-naming convention.
#
# Login nodes have no GPU, so probe.py must run through SLURM.
#
# Usage:
#   ENC_DIR=<abs path> DATASET=mosei APPROACH=5 sbatch probe_ckpt.slurm
#
# Mid-training snapshots have no train_meta.json (it is only written when the run
# finishes), and without it the probe cannot tell this is a decomp_R run and will
# not use the concat readout. If FILM is given and train_meta.json is absent, one
# is synthesised below from the run directory's own metadata where possible.
#
#   ENC_DIR=$SCRATCH/Output/multibench/mosei/approach5/<run>/checkpoints/ep0060 \
#   DATASET=mosei APPROACH=5 FILM=simplex_enc_decomp_R PROJ_DIM=64 ENC_DIM=40 \
#   SIMPLEX_SIDE=5 sbatch probe_ckpt.slurm
#SBATCH --job-name=probe_ckpt
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge

: "${ENC_DIR:?set ENC_DIR to the checkpoint directory to probe}"
DATASET="${DATASET:-mosei}"
APPROACH="${APPROACH:-5}"
MODE="${MODE:-validation}"
FILM="${FILM:-}"
PROJ_DIM="${PROJ_DIM:-64}"
ENC_DIM="${ENC_DIM:-40}"
SIMPLEX_SIDE="${SIMPLEX_SIDE:-5}"
BATCH_SIZE="${BATCH_SIZE:-64}"
# amp = sqrt(lambda) amplitude scaling (original). dim = allocate
# round(lambda*proj_dim) DIMENSIONS per block. Under amp a linear probe can undo
# the scaling, so only which blocks are non-zero matters; dim makes lambda a real
# continuous axis. A non-amp readout writes to <enc_dir>/readout_<mode>/ so it
# cannot overwrite the amp results it is being compared against.
READOUT="${READOUT:-amp}"   # amp | dim | dim_rand | dim_pca | none
SCALER="${SCALER:-standard}"   # standard | center | none  (center = no whitening)
TUNE_C="${TUNE_C:-0}"          # 1 = tune logistic C in the lambda sweep
PROBE_FIT="${PROBE_FIT:-valid}"
# multitask datasets only: probe ONE task (e.g. T). Empty = every usable task.
TASK="${TASK:-}"   # valid | train | trainval  (see probe.py --probe_fit)
WIDE_C="${WIDE_C:-0}"   # 1 = widened C grid (1e-3..1e4); reported results use 0
PCA_SHARED="${PCA_SHARED:-0}"      # 1 = one PCA basis per block (default: per-lambda)          # 1 = widened C grid (1 .. 1e6); default grid saturates
# Evaluate test at a FIXED preference instead of the per-seed validation argmax,
# e.g. FIXED_LAM="0.0,0.25,0.75". Empty = argmax as before.
FIXED_LAM="${FIXED_LAM:-}"
# Where the JSONs land. Empty = beside the checkpoint (the historical behaviour,
# which is how the reported numbers got written). Set it for any RE-probe of a run
# whose stored numbers are still the reference: probe.py derives
# <out>/readout_<r>/fixedlam_<lam>/ from it, so leaving it empty overwrites the
# reference in place and the old number is gone.
OUT_DIR="${OUT_DIR:-}"
# Which probe implementation to run. The default is the live one. Point it at a
# historical copy (e.g. probe_sept.py, extracted from the paper commit) to test
# whether a number that no longer reproduces moved because of the CODE or because
# of the environment -- same weights, same data, same torch/sklearn, only this differs.
PROBE_SCRIPT="${PROBE_SCRIPT:-pareto_ssl/multibench/probe.py}"

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

echo "=== PROBE CKPT: $ENC_DIR  dataset=$DATASET approach=$APPROACH mode=$MODE film=$FILM readout=$READOUT ==="
ls "$ENC_DIR"

# Synthesise train_meta.json for a mid-training snapshot. Prefer copying the parent
# run's file if it already exists (i.e. the run finished); otherwise build a minimal
# one, which is all the probe reads: film_mode, proj_dim, enc_dim, simplex_side.
if [ ! -f "$ENC_DIR/train_meta.json" ]; then
    PARENT_META="$(dirname "$(dirname "$ENC_DIR")")/train_meta.json"
    if [ -f "$PARENT_META" ]; then
        cp "$PARENT_META" "$ENC_DIR/train_meta.json"
        echo "  copied train_meta.json from the finished parent run"
    elif [ -n "$FILM" ]; then
        python - "$ENC_DIR" "$FILM" "$PROJ_DIM" "$ENC_DIM" "$SIMPLEX_SIDE" "$APPROACH" <<'PY'
import json, sys
d, film, pd, ed, side, ap = sys.argv[1:7]
json.dump({"approach": int(ap), "method": "simclr_single_per_batch",
           "film_mode": film, "proj_dim": int(pd), "enc_dim": int(ed),
           "simplex_side": int(side), "lora_branches": 2,
           "_synthesised": "mid-training snapshot; parent run had not written train_meta yet"},
          open(d + "/train_meta.json", "w"), indent=2)
print("  synthesised train_meta.json:", film, "proj_dim", pd, "enc_dim", ed)
PY
    else
        echo "  WARNING: no train_meta.json and no FILM given — the probe will assume film_mode=none"
    fi
fi

# --film_mode matters even though train_meta carries it: run_validation reads the
# metadata, but several diagnostics keep their own copy of the CLI value. Passing it
# explicitly removes the ambiguity.
FILM_FLAG=""
[ -n "$FILM" ] && FILM_FLAG="--film_mode $FILM"

python "$PROBE_SCRIPT" \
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
    --probe_fit "$PROBE_FIT" \
    ${TASK:+--task "$TASK"} \
    --device cuda

echo "PROBE CKPT DONE -> $ENC_DIR"
