#!/bin/bash
# Sync the PID analysis code + 15-shapes data to Jean-Zay.
#
# Run from Neurospin:
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/sync_pid_to_jeanzay.sh
#
# What it does:
#   1. Syncs pid_analysis/ code to Jean-Zay
#   2. Optionally syncs trifeatures_15shapes_corr00/ images (~GB, slow, ask first)

set -e

JZ_USER="ulq59dy"
JZ_HOST="jean-zay.idris.fr"
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/${JZ_USER}"

LOCAL_PROGRAM="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program"
LOCAL_SHAPES="${LOCAL_PROGRAM}/CoMM/data/trifeatures_15shapes_corr00"

REMOTE_CODE="${JZ_SCRATCH}/pareto_ssl_multibench"
REMOTE_SHAPES="${JZ_SCRATCH}/data/trifeatures_15shapes_corr00"

echo "============================================================"
echo " PID Analysis — Jean-Zay Sync"
echo " Code → ${REMOTE_CODE}/pareto_ssl/multibench/pid_analysis/"
echo "============================================================"

# ── 1. Sync pid_analysis code ────────────────────────────────────────────────
echo ""
echo "=== [1/2] Syncing pid_analysis code ==="
rsync -avz --progress \
    --exclude="__pycache__" --exclude="*.pyc" --exclude="results/" \
    "${LOCAL_PROGRAM}/pareto_ssl/multibench/pid_analysis/" \
    "${JZ_USER}@${JZ_HOST}:${REMOTE_CODE}/pareto_ssl/multibench/pid_analysis/"

# create results dir on Jean-Zay
ssh "${JZ_USER}@${JZ_HOST}" "mkdir -p ${JZ_SCRATCH}/Output/pid_analysis ${JZ_SCRATCH}/Output/logs"

# ── 2. Optionally sync 15-shapes images ──────────────────────────────────────
echo ""
echo "=== [2/2] 15-shapes images ==="
echo "  This dataset is large. Sync it? [y/N]"
read -r REPLY
if [[ "$REPLY" =~ ^[Yy]$ ]]; then
    echo "  Syncing ${LOCAL_SHAPES}/ → Jean-Zay..."
    rsync -avz --progress \
        "${LOCAL_SHAPES}/" \
        "${JZ_USER}@${JZ_HOST}:${REMOTE_SHAPES}/"
    echo "  Done."
else
    echo "  Skipped. Run with --skip-shapes on Jean-Zay if images not present."
fi

echo ""
echo "============================================================"
echo " DONE. On Jean-Zay login node:"
echo "   cd ${REMOTE_CODE}"
echo "   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_pid.sh"
echo "   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_pid.sh --no-shapes"
echo "============================================================"
