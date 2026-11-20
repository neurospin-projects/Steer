#!/bin/bash
# Probe the lambda-BLIND baselines (comm / gmc / factorcl) on the 7-label MOSEI
# build, under the matched protocol.
#
# WHY A SEPARATE SCRIPT: the baselines were trained on `mosei`, so their
# checkpoints live in  Output/multibench/mosei/approach2/<method>_filmnone_base_seedN.
# The labels, however, come from `mosei_multitask`. The standard launcher derives
# ENC_DIR from the dataset name and would look under mosei_multitask/approach2/,
# which does not exist. SSL training is label-free, so probing mosei checkpoints
# against multitask labels is valid -- only the read-out target changes.
#
# `matched` (not `validation`) is required: validation mode expects the four-head
# lambda-method layout and dies on proj_v_r.pth, which a joint-encoder baseline
# never writes. probe.py loops over all 7 labels internally for a multitask dataset.
#
# Submit:  METHOD=comm SEED=42 sbatch probe_baselines_multitask.slurm
# or:      bash launch_probe_baselines_multitask.sh
#SBATCH --job-name=mtbase
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge

METHOD=${METHOD:-comm}
# Extra tag in the TRAINING dir name, e.g. _pd7_official (FactorCL published recipe at
# matched width) or _pd32 (clip / cross_self at 2x32=64). Empty = the original runs.
RUN_TAG=${RUN_TAG:-}
# set -> also dump the probed representations (+ 7-label vector) for offline analysis
SAVE_Z_DIR=${SAVE_Z_DIR:-}
PROBE_FIT=${PROBE_FIT:-valid}
SEED=${SEED:-42}
APPROACH=${APPROACH:-2}

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
# checkpoints from the MOSEI run; labels from the multitask build
ENC_DIR="$SCRATCH/Output/multibench/mosei/approach${APPROACH}/${METHOD}_filmnone${RUN_TAG}_base_seed${SEED}"
OUT_DIR="$SCRATCH/Output/probe/multibench/mosei_multitask/approach${APPROACH}/${METHOD}_filmnone${RUN_TAG}_base_matched_seed${SEED}"

cd "$SCRATCH_ROOT"
source "$SCRATCH/env_jeanzay/bin/activate"

echo "=== MT BASELINE PROBE: ${METHOD}${RUN_TAG} seed=$SEED ==="
if [ ! -d "$ENC_DIR" ]; then
    echo "ERROR: no checkpoint dir at $ENC_DIR"; exit 1
fi
ls "$ENC_DIR"/*.pth >/dev/null 2>&1 || { echo "ERROR: no .pth in $ENC_DIR"; exit 1; }
mkdir -p "$OUT_DIR"

python pareto_ssl/multibench/probe.py \
    --enc_dir  "$ENC_DIR" \
    --dataset  mosei_multitask \
    --approach "$APPROACH" \
    --film_mode none \
    --mode     matched \
    --modality both \
    --out_dir  "$OUT_DIR" \
    --probe_fit "$PROBE_FIT" \
    ${SAVE_Z_DIR:+--save_z "$SAVE_Z_DIR/${METHOD}_filmnone${RUN_TAG}_base_matched_seed${SEED}.npz"} \
    --device   cuda

echo "MT BASELINE PROBE DONE -> $OUT_DIR"
