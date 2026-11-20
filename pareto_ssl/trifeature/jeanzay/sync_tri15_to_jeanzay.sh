#!/bin/bash
# Sync the tri15_corr* working set to Jean-Zay.
#
# THIS is the Trifeature data the benchmark actually reads. run_trifeature_corr.slurm
# points at CoMM/data/tri15_corr${CORR} -- 2800 records x 3 modalities, ~8400 PNGs.
# Do not confuse it with CoMM/data/trifeatures_15shapes_corr00, a separate 50000-record
# set (150k PNGs) that no current template uses.
#
#   bash pareto_ssl/trifeature/jeanzay/sync_tri15_to_jeanzay.sh              # corr00 only
#   DATASETS="tri15_corr00 tri15_corr25 tri15_corr50 tri15_corr75" bash ...  # whole sweep
#
# One streamed tar per dataset rather than per-file rsync: these are thousands of
# ~800 B PNGs, where rsync's per-file round-trip dominates the transfer.

set -e

JZ_USER="ulq59dy"
JZ_HOST="jean-zay.idris.fr"
# ssh alias from ~/.ssh/config; picks up ForwardAgent/keepalives that user@host skips.
JZ="${JZ:-jeanzay}"
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/${JZ_USER}"

LOCAL_PROGRAM="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program"
REMOTE_CODE="${JZ_SCRATCH}/pareto_ssl_multibench"
DATASETS="${DATASETS:-tri15_corr00}"

echo "============================================================"
echo " Trifeature tri15 working set -> Jean-Zay"
echo " Host     : ${JZ}  (ssh alias -> ${JZ_USER}@${JZ_HOST})"
echo " Datasets : ${DATASETS}"
echo " Dest     : ${REMOTE_CODE}/CoMM/data/<dataset>/"
echo "============================================================"

for ds in ${DATASETS}; do
    SRC="${LOCAL_PROGRAM}/CoMM/data/${ds}"
    DST="${REMOTE_CODE}/CoMM/data/${ds}"
    echo ""
    echo "=== ${ds} ==="
    [ -f "${SRC}/metadata.json" ] || { echo "  SKIP: ${SRC}/metadata.json not found"; continue; }
    # metadata.json in these sets stores RELATIVE paths ("M1_shape_R_U1/000000.png"),
    # so unlike trifeatures_15shapes_corr00 there is nothing to patch after transfer.
    python3 -c "
import json; r = json.load(open('${SRC}/metadata.json'))
print(f'  local: n={len(r)} |R|={len({x[\"R\"] for x in r})} corr_U2_with_R={r[0].get(\"corr_U2_with_R\")}')
k = [v for v in r[0] if v.endswith('_path')]
print('  path style:', {v: r[0][v] for v in k})"
    echo "  streaming tar ..."
    ssh "${JZ}" "mkdir -p ${DST}"
    tar -C "${SRC}" -czf - . | ssh "${JZ}" "tar -C ${DST} -xzf -"
    echo "  remote:"
    ssh "${JZ}" "cd ${DST} && for m in M1_shape_R_U1 M2_texture_R_U2 M3_color_R_U3; do [ -d \$m ] && echo \"    \$m: \$(ls \$m | wc -l) files\"; done; ls -la metadata.json"
done

echo ""
echo "============================================================"
echo " DONE"
echo "============================================================"
