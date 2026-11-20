#!/bin/bash
# Sync MultiBench Pareto-SSL code + datasets to Jean-Zay.
#
# Run from a neurospin machine that can reach Jean-Zay via SSH:
#   bash pareto_ssl/multibench/jeanzay/sync_to_jeanzay.sh
#
# What it does:
#   1. rsync code (pareto_ssl/ + CoMM/) to $SCRATCH/pareto_ssl_multibench/
#   2. rsync datasets (mosi_data.pkl, humor.pkl) to $SCRATCH/data/multibench/
#   3. Create output/log directories on Jean-Zay
#   4. Patch CoMM/dataset/catalog.json on Jean-Zay with the new data paths
#   5. Print the environment setup command to run on the Jean-Zay login node

set -e

JZ_USER="ulq59dy"
JZ_HOST="jean-zay.idris.fr"
# ssh alias from ~/.ssh/config; picks up ForwardAgent/keepalives that user@host skips.
JZ="${JZ:-jeanzay}"
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/${JZ_USER}"

LOCAL_PROGRAM="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program"
LOCAL_MOSI="${LOCAL_PROGRAM}/CoMM/data/mosi/mosi_data.pkl"
LOCAL_HUMOR="${LOCAL_PROGRAM}/CoMM/data/humor/humor.pkl"
LOCAL_MUSTARD="${LOCAL_PROGRAM}/CoMM/data/sarcasm/sarcasm.pkl"
# 7 emotion labels + their time intervals, extracted from the 12.4 GB
# mosei_unalign.hdf5. Only "All Labels" is needed for the multitask join, so we
# ship 40 MB instead of the whole unaligned archive. The ALIGNED mosei.hdf5 is
# useless here — it has no `intervals`, and the intervals are the join key.
LOCAL_MOSEI_L7="${LOCAL_PROGRAM}/CoMM/data/mosei/mosei_labels7.hdf5"
# CH-SIMS (MMSA unaligned_39.pkl) -- separate text/vision/audio/multimodal labels
LOCAL_CHSIMS="${LOCAL_PROGRAM}/data/multibench/chsims/unaligned_39.pkl"

REMOTE_CODE="${JZ_SCRATCH}/pareto_ssl_multibench"
REMOTE_DATA="${JZ_SCRATCH}/data/multibench"

echo "============================================================"
echo " Pareto SSL MultiBench — Jean-Zay Sync"
echo " Host   : ${JZ}  (ssh alias -> ${JZ_USER}@${JZ_HOST})"
echo " Code → : ${REMOTE_CODE}/"
echo " Data → : ${REMOTE_DATA}/"
echo "============================================================"
echo ""

# ── 1. Sync code ──────────────────────────────────────────────────────────────
# Only the files multibench actually imports — NOT mmimdb/, NOT results.
# results/ is EXCLUDED deliberately: it is where pull_outputs.sh deposits what we
# fetch FROM Jean-Zay (Output/, probe/, tb_logs/, _jeanzay_code_mirror/) and had
# grown to ~20 GB. Pushing it back up is pure waste and risks overwriting live
# job output with a stale local copy.
echo "=== [1/4] Syncing code ==="

# pareto_ssl core files (losses, factorcl, networks, benchmark, config)
# --include="*/" needed so rsync descends into subdirectories before hitting --exclude="*"
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --exclude="results/" --exclude="results_*/" --include="*/" --include="*.py" --include="*.yaml" --exclude="*" "${LOCAL_PROGRAM}/pareto_ssl/" "${JZ}:${REMOTE_CODE}/pareto_ssl/"

# pareto_ssl/multibench/ subfolder (our benchmark + probe + jeanzay scripts)
# data_catalog.json is MACHINE-LOCAL config, not code: it maps dataset names to
# paths on THIS filesystem. Jean-Zay needs ABSOLUTE paths under $SCRATCH/data/
# because relative entries resolve against the code tree
# ($SCRATCH/pareto_ssl_multibench/), which is not where the data lives. This
# rsync has no --include filter, so it used to overwrite the remote catalog with
# the local one -- silently breaking every dataset path, and dropping entries
# (mosei_multitask) that only exist remotely. Never sync it.
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --exclude="generated_jobs/" --exclude="results/" --exclude="data_catalog.json" "${LOCAL_PROGRAM}/pareto_ssl/multibench/" "${JZ}:${REMOTE_CODE}/pareto_ssl/multibench/"

# pareto_ssl/trifeature/ subfolder (image benchmark + probe + jeanzay scripts)
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --exclude="results/" --exclude="results_*/" "${LOCAL_PROGRAM}/pareto_ssl/trifeature/" "${JZ}:${REMOTE_CODE}/pareto_ssl/trifeature/"

# pareto_ssl/ablations/ subfolder (ablation launchers + slurm + analysis).
# Needed as its own rsync: the pareto_ssl/ sync above filters to *.py/*.yaml, so the
# .sh and .slurm in here would never reach Jean-Zay without this line.
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --exclude="generated_jobs/" --exclude="results_*/" "${LOCAL_PROGRAM}/pareto_ssl/ablations/" "${JZ}:${REMOTE_CODE}/pareto_ssl/ablations/"

# CoMM (data loader + model code, no data files)
# Exclude catalog.json — it gets patched once with Jean-Zay paths and must not be overwritten
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --exclude="data/" --exclude="dataset/catalog.json" "${LOCAL_PROGRAM}/CoMM/" "${JZ}:${REMOTE_CODE}/CoMM/"
echo ""

# ── 2. Sync datasets ──────────────────────────────────────────────────────────
# SKIP_DATA=1 skips the ~1.7 GB of MultiBench pickles. Use it when the run you
# are preparing does not touch mosi/humor/mustard/mosei/chsims (e.g. a
# Trifeature-only experiment) — those ship via the trifeature sync script.
if [ "${SKIP_DATA:-0}" = "1" ]; then
echo "=== [2/4] Syncing datasets — SKIPPED (SKIP_DATA=1) ==="
else
echo "=== [2/4] Syncing datasets (154MB + 1.22GB + 208MB — this takes a while) ==="
ssh "${JZ}" "mkdir -p ${REMOTE_DATA}/mosi ${REMOTE_DATA}/humor ${REMOTE_DATA}/mustard ${REMOTE_DATA}/mosei_multitask ${REMOTE_DATA}/chsims"
rsync -avz --progress "${LOCAL_MOSI}"    "${JZ}:${REMOTE_DATA}/mosi/mosi_data.pkl"
rsync -avz --progress "${LOCAL_HUMOR}"   "${JZ}:${REMOTE_DATA}/humor/humor.pkl"
rsync -avz --progress "${LOCAL_MUSTARD}" "${JZ}:${REMOTE_DATA}/mustard/mustard.pkl"
[ -f "${LOCAL_MOSEI_L7}" ] && rsync -avz --progress "${LOCAL_MOSEI_L7}" "${JZ}:${REMOTE_DATA}/mosei_multitask/mosei_labels7.hdf5"
[ -f "${LOCAL_CHSIMS}" ] && rsync -avz --progress "${LOCAL_CHSIMS}" "${JZ}:${REMOTE_DATA}/chsims/unaligned_39.pkl" || echo "  (CH-SIMS not present locally -- skipped)"
fi
echo ""

# ── 3. Create output / log directories ────────────────────────────────────────
echo "=== [3/4] Creating output directories ==="
ssh "${JZ}" "mkdir -p ${JZ_SCRATCH}/Output/logs ${JZ_SCRATCH}/Output/multibench/mosi ${JZ_SCRATCH}/Output/multibench/humor ${JZ_SCRATCH}/Output/multibench/mustard ${JZ_SCRATCH}/Output/probe/multibench/mosi ${JZ_SCRATCH}/Output/probe/multibench/humor ${JZ_SCRATCH}/Output/probe/multibench/mustard ${JZ_SCRATCH}/Output/multibench/mosei_multitask ${JZ_SCRATCH}/Output/probe/multibench/mosei_multitask ${JZ_SCRATCH}/Output/multibench/chsims ${JZ_SCRATCH}/Output/probe/multibench/chsims ${JZ_SCRATCH}/Output/trifeature/approach4 ${JZ_SCRATCH}/Output/trifeature/approach5 ${JZ_SCRATCH}/Output/probe/trifeature/approach4 ${JZ_SCRATCH}/Output/probe/trifeature/approach5"
echo ""

# ── 4. Patch catalog.json on Jean-Zay ────────────────────────────────────────
echo "=== [4/4] Patching CoMM/dataset/catalog.json on Jean-Zay ==="
CATALOG_PATH="${REMOTE_CODE}/CoMM/dataset/catalog.json"
# The catalog affect_data.py actually reads (see the note in the python below).
MB_CATALOG_PATH="${REMOTE_CODE}/pareto_ssl/multibench/data_catalog.json"
ssh "${JZ}" "python3 -c \"
import json
with open('${CATALOG_PATH}') as f:
    cat = json.load(f)
cat['mosi']['path']    = '${REMOTE_DATA}/mosi/mosi_data.pkl'
cat['humor']['path']   = '${REMOTE_DATA}/humor/humor.pkl'
cat['sarcasm']['path'] = '${REMOTE_DATA}/mustard/mustard.pkl'
cat['mustard']['path'] = '${REMOTE_DATA}/mustard/mustard.pkl'
cat['mosei']   = {'path': '${REMOTE_DATA}/mosei/mosei_senti_data.pkl'}
cat['avmnist'] = {'path': '${REMOTE_DATA}/avmnist'}
cat['enrico']  = {'path': '${REMOTE_DATA}/enrico/dataset'}
cat['mosei_multitask'] = {'path': '${REMOTE_DATA}/mosei_multitask/mosei_multitask_data.pkl'}
cat['chsims'] = {'path': '${REMOTE_DATA}/chsims/unaligned_39.pkl'}
with open('${CATALOG_PATH}', 'w') as f:
    json.dump(cat, f, indent=4)
# SECOND catalog, and the one that actually matters for training/probing:
# pareto_ssl/multibench/affect_data.py:data_path() reads data_catalog.json next to
# itself (MB_DATA_CATALOG is never set anywhere), NOT CoMM/dataset/catalog.json.
# It was maintained by hand remotely, while step 2's rsync of pareto_ssl/multibench/
# overwrote it with the LOCAL copy -- whose paths are relative to the repo root and
# so resolve to \$SCRATCH/pareto_ssl_multibench/data/..., where no data lives, and
# which has no mosei_multitask entry at all. Writing it here from the same absolute
# paths keeps the two catalogs consistent and makes the sync idempotent.
with open('${MB_CATALOG_PATH}', 'w') as f:
    json.dump(cat, f, indent=1)
print('data_catalog.json updated ->', '${MB_CATALOG_PATH}')
print('catalog.json updated')
print('  mosi    →', cat['mosi']['path'])
print('  humor   →', cat['humor']['path'])
print('  mustard →', cat['mustard']['path'])
print('  mosei   →', cat['mosei']['path'])
print('  avmnist →', cat['avmnist']['path'])
print('  enrico  →', cat['enrico']['path'])
print('  mosei_multitask →', cat['mosei_multitask']['path'])
print('  chsims  →', cat['chsims']['path'])
\""
echo ""

echo "============================================================"
echo " DONE"
echo ""
echo " Next steps on the Jean-Zay LOGIN NODE:"
echo "   cd ${REMOTE_CODE}/pareto_ssl/multibench/jeanzay"
echo "   bash setup_env_jeanzay.sh        # first time only"
echo "   bash launch_all.sh 1 2           # approaches 1 & 2"
echo "   bash launch_probe.sh 1 2 3 4     # probes (after training)"
echo "============================================================"
