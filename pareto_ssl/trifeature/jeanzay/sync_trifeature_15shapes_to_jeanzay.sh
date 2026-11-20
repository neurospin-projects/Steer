#!/bin/bash
# Sync 15-shapes trifeature Pareto-SSL code + dataset to Jean-Zay.
#
# This mirrors the exact rosette setup used to produce
# pareto_ssl/results_15shapes/ (pareto_ssl/benchmark.py, NOT the older
# approach-4/5-only pareto_ssl/trifeature/benchmark_trifeature.py).
#
# Run from the Program directory:
#   bash pareto_ssl/trifeature/jeanzay/sync_trifeature_15shapes_to_jeanzay.sh
#
# What it does:
#   1. rsync pareto_ssl/ core (benchmark.py, datasets.py, networks.py, losses.py,
#      factorcl.py, plot_pareto.py, pareto_config.yaml, ...)
#   2. rsync CoMM/ code (models/alexnet.py, models/input_adapters.py,
#      models/mmfusion.py, ... — no data)
#   3. stream trifeatures_15shapes_corr00 images + metadata.json as one tar
#      (RSYNC_IMAGES=1 for the old per-file rsync, e.g. to top up a partial upload)
#   4. Patch metadata.json on Jean-Zay with the correct remote paths
#   5. Create the pareto_ssl/results_15shapes/ output directory (same relative
#      path as rosette, so results land in the same structure)

set -e

JZ_USER="ulq59dy"
JZ_HOST="jean-zay.idris.fr"
# ssh alias from ~/.ssh/config; picks up ForwardAgent/keepalives that user@host skips.
JZ="${JZ:-jeanzay}"
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/${JZ_USER}"

LOCAL_PROGRAM="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program"
LOCAL_DATA="${LOCAL_PROGRAM}/CoMM/data/trifeatures_15shapes_corr00"

REMOTE_CODE="${JZ_SCRATCH}/pareto_ssl_multibench"
REMOTE_DATA="${REMOTE_CODE}/CoMM/data/trifeatures_15shapes_corr00"

echo "============================================================"
echo " Pareto SSL Trifeature 15-shapes — Jean-Zay Sync"
echo " Host   : ${JZ}  (ssh alias -> ${JZ_USER}@${JZ_HOST})"
echo " Code → : ${REMOTE_CODE}/pareto_ssl/"
echo " Data → : ${REMOTE_DATA}/"
echo "============================================================"
echo ""

# ── 1. Sync pareto_ssl core ───────────────────────────────────────────────────
echo "=== [1/5] Syncing pareto_ssl core ==="
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --include="*/" --include="*.py" --include="*.yaml" --exclude="*" "${LOCAL_PROGRAM}/pareto_ssl/" "${JZ}:${REMOTE_CODE}/pareto_ssl/"
echo ""

# ── 2. Sync trifeature subfolder (jeanzay launch scripts included) ───────────
echo "=== [2/5] Syncing pareto_ssl/trifeature/ ==="
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" "${LOCAL_PROGRAM}/pareto_ssl/trifeature/" "${JZ}:${REMOTE_CODE}/pareto_ssl/trifeature/"
echo ""

# ── 3. Sync CoMM code (benchmark.py imports models.alexnet / input_adapters / mmfusion) ──
echo "=== [3/5] Syncing CoMM code ==="
rsync -avz --progress --exclude="__pycache__" --exclude="*.pyc" --exclude="data/" --exclude="dataset/catalog.json" "${LOCAL_PROGRAM}/CoMM/" "${JZ}:${REMOTE_CODE}/CoMM/"
echo ""

# ── 4. Sync image data ────────────────────────────────────────────────────────
# ONE tar stream, not 150k rsync round-trips. The dataset is 3 x 50000 PNGs at
# ~800 B each: rsync's per-file protocol overhead dominates completely and turns
# a 122 MB transfer into hours. A single streamed tar moves it in minutes.
# -z is worth it despite PNGs being incompressible: tar writes a 512 B header per
# file, so ~75 MB of this payload is headers, and those gzip to almost nothing.
# RSYNC_IMAGES=1 falls back to the old per-file path (useful to top up a partial
# upload, where tar would resend everything).
echo "=== [4/5] Syncing trifeatures_15shapes_corr00 images ==="
for m in M1_shape_R_U1 M2_texture_R_U2 M3_color_R_U3; do
    n=$(ls "${LOCAL_DATA}/${m}" 2>/dev/null | wc -l)
    echo "  local ${m}: ${n} files"
    [ "$n" -gt 0 ] || { echo "ERROR: ${LOCAL_DATA}/${m} is empty or missing"; exit 1; }
done
ssh "${JZ}" "mkdir -p ${REMOTE_DATA}"
if [ "${RSYNC_IMAGES:-0}" = "1" ]; then
    echo "  (RSYNC_IMAGES=1 -> per-file rsync)"
    ssh "${JZ}" "mkdir -p ${REMOTE_DATA}/M1_shape_R_U1 ${REMOTE_DATA}/M2_texture_R_U2 ${REMOTE_DATA}/M3_color_R_U3"
    rsync -az --info=progress2 "${LOCAL_DATA}/M1_shape_R_U1/" "${JZ}:${REMOTE_DATA}/M1_shape_R_U1/"
    rsync -az --info=progress2 "${LOCAL_DATA}/M2_texture_R_U2/" "${JZ}:${REMOTE_DATA}/M2_texture_R_U2/"
    rsync -az --info=progress2 "${LOCAL_DATA}/M3_color_R_U3/" "${JZ}:${REMOTE_DATA}/M3_color_R_U3/"
    rsync -avz "${LOCAL_DATA}/metadata.json" "${JZ}:${REMOTE_DATA}/metadata.json"
else
    echo "  streaming tar (122 MB, 150k files) ..."
    # --checkpoint prints progress to stderr every 5000 files; without it this
    # looks hung for tens of minutes. Reading 150k tiny files off the NeuroSpin
    # mount — not the network — is the bottleneck, so expect ~20-40 min.
    tar -C "${LOCAL_DATA}" --checkpoint=5000 --checkpoint-action=echo="  .. %u files" -czf - M1_shape_R_U1 M2_texture_R_U2 M3_color_R_U3 metadata.json | ssh "${JZ}" "tar -C ${REMOTE_DATA} -xzf -"
fi
echo "  remote file counts:"
ssh "${JZ}" "for m in M1_shape_R_U1 M2_texture_R_U2 M3_color_R_U3; do echo \"    \$m: \$(ls ${REMOTE_DATA}/\$m 2>/dev/null | wc -l)\"; done; ls -la ${REMOTE_DATA}/metadata.json"
echo ""

# ── 5. Patch metadata.json + create output dirs on Jean-Zay ─────────────────
echo "=== [5/5] Patching metadata.json paths + creating output dirs ==="
LOCAL_PREFIX="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/CoMM/data/trifeatures_15shapes_corr00"
ssh "${JZ}" "python3 -c \"
import json
path = '${REMOTE_DATA}/metadata.json'
with open(path) as f:
    records = json.load(f)
for r in records:
    for key in ('M1_path', 'M2_path', 'M3_path'):
        if key in r:
            r[key] = r[key].replace('${LOCAL_PREFIX}', '${REMOTE_DATA}')
with open(path, 'w') as f:
    json.dump(records, f)
print(f'Patched {len(records)} records')
print('  sample M1_path:', records[0]['M1_path'])
\""
ssh "${JZ}" "mkdir -p ${JZ_SCRATCH}/Output/logs ${REMOTE_CODE}/pareto_ssl/results_15shapes"
echo ""

echo "============================================================"
echo " DONE"
echo ""
echo " Next steps on the Jean-Zay LOGIN NODE:"
echo "   cd ${REMOTE_CODE}"
echo "   bash pareto_ssl/trifeature/jeanzay/launch_benchmark_15shapes.sh comm simclr_single_per_batch   # smoke test"
echo "   bash pareto_ssl/trifeature/jeanzay/launch_benchmark_15shapes.sh                                # replicate all 8 rosette methods"
echo "   bash pareto_ssl/trifeature/jeanzay/launch_benchmark_15shapes.sh simclr_lora_curve simclr_lora_enc_curve   # LoRA, once ready"
echo "============================================================"
