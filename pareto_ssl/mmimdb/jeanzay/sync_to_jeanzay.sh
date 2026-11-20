#!/bin/bash
# Sync the pareto_ssl folder to Jean-Zay and set up the HuggingFace model cache.
#
# Run this from a neurospin machine that can reach Jean-Zay via SSH:
#   bash sync_to_jeanzay.sh
#
# It does three things:
#   1. rsync the entire pareto_ssl folder (code + dataset + checkpoint) to $SCRATCH
#   2. Create output and log directories on JZ
#   3. Print the command to pre-download BLIP2 on the JZ login node

JZ_USER="ulq59dy"
JZ_HOST="jean-zay.idris.fr"
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/${JZ_USER}"
LOCAL_PROGRAM="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program"

echo "=== Syncing pareto_ssl → Jean-Zay ==="
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --exclude="results/" --exclude="features/" "${LOCAL_PROGRAM}/pareto_ssl" "${JZ_USER}@${JZ_HOST}:${JZ_SCRATCH}/pareto_ssl_mmimdb/"

echo ""
echo "=== Creating directories on Jean-Zay ==="
ssh "${JZ_USER}@${JZ_HOST}" "mkdir -p ${JZ_SCRATCH}/Output/logs ${JZ_SCRATCH}/Output/pareto_ssl_mmimdb ${JZ_SCRATCH}/hf_cache"

echo ""
echo "=== DONE ==="
echo ""

