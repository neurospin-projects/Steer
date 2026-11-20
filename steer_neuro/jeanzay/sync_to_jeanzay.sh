#!/bin/bash
# Push prism_neuro + DeepLearning_Tracto CODE to Jean-Zay. Data (crops/
# checkpoints under DATA_ROOT/CHAMPO_SRC, plus prism_neuro/data/ and
# results/reference_embeddings/ -- external inputs and our own computed
# reference embeddings) is pushed separately by hand; this script is only
# for the iterate-locally-then-push-code loop.
#
# Run from a neurospin machine that can reach Jean-Zay via SSH:
#   bash prism_neuro/jeanzay/sync_to_jeanzay.sh
#
# Mirrors the pattern in pareto_ssl/multibench/jeanzay/sync_to_jeanzay.sh:
# code only, never local results/ or Output_local/ (pull_outputs.sh's territory,
# pushing it back up would risk overwriting live Jean-Zay job output with a
# stale local copy).
set -e

JZ="jeanzay"  # ~/.ssh/config alias -- encodes user/host/identity/port for you
JZ_USER="ulq59dy"  # still needed for constructing remote PATHS (CODE_ROOT), not for the ssh/rsync destination
CODE_ROOT="/lustre/fsn1/projects/rech/miu/${JZ_USER}"

LOCAL_PROGRAM="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program"

echo "============================================================"
echo " prism_neuro — Jean-Zay code sync"
echo " Host : ${JZ}"
echo " Code : ${CODE_ROOT}/{prism_neuro,DeepLearning_Tracto}/"
echo "============================================================"
echo ""

echo "=== [1/2] Syncing prism_neuro/ ==="
rsync -avz --progress \
  --exclude="__pycache__" --exclude="*.pyc" \
  --exclude="Output_local/" --exclude="results/" --exclude="data/" \
  "${LOCAL_PROGRAM}/prism_neuro/" "${JZ}:${CODE_ROOT}/prism_neuro/"
echo ""

echo "=== [2/2] Syncing DeepLearning_Tracto/ ==="
rsync -avz --progress \
  --exclude="__pycache__" --exclude="*.pyc" --exclude="outputs/" \
  "${LOCAL_PROGRAM}/DeepLearning_Tracto/" "${JZ}:${CODE_ROOT}/DeepLearning_Tracto/"
echo ""

echo "=== ensuring prism_neuro/logs/ exists (every #SBATCH --output=logs/... needs this pre-created) ==="
ssh "${JZ}" "mkdir -p ${CODE_ROOT}/prism_neuro/logs"
echo ""

echo "============================================================"
echo " DONE"
echo ""
echo " Next steps on the Jean-Zay LOGIN NODE:"
echo "   mkdir -p ${CODE_ROOT}/Output_prism_neuro/{bottleneck,last_stage,full}   # first time only"
echo "   cd ${CODE_ROOT}/prism_neuro"
echo "   sbatch launch_jeanzay.slurm bottleneck"
echo "   sbatch launch_jeanzay.slurm last_stage"
echo "   sbatch launch_jeanzay.slurm full"
echo "============================================================"
