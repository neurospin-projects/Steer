#!/bin/bash
# Run the 6-cell encoder-vs-read-out ablation on ALL THREE datasets.
#
# The two factors are evaluated on CMU-MOSEI, UR-FUNNY and AV-MNIST, 5 seeds each,
# each dataset at the configuration its own reported row uses (including AV-MNIST's
# probe_fit=train). Nothing dataset-specific lives here -- ablation_2x2_probe.sh
# owns that -- this only sequences them and refuses to pretend a dataset is ready
# when it is not.
#
# READINESS. Every cell needs two RETRAINED checkpoints, both under
# approach5/ablation/: `--ablation full` (lambda-conditioned) and
# `--ablation loss_only` (blind). Both come from launch_2x2_train.sh, so no cell
# comes from a different state of the code -- and the paper's own
# ..._lc025_m5_base_seed* checkpoints are never touched. A dataset that is not
# ready is NOT silently skipped: it is listed with the command that fixes it, and
# the script exits non-zero so this cannot look like a complete run in a log.
#
# Usage:
#   bash pareto_ssl/ablations/jeanzay/launch_2x2_all.sh
#   DRY=1 bash ...        # readiness report only, submit nothing
set -u

DATASETS=${DATASETS:-"mosei humor avmnist"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
STAMP=${STAMP:-$(date +%Y%m%d)}
DRY=${DRY:-0}
BLIND_ARM=loss_only
COND_ARM=full
NAME_BASE="simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_lc025"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

gatekey() { case "$1" in mosei) echo mosei_main ;; humor) echo urfunny ;;
                         avmnist) echo avmnist ;; *) echo "UNKNOWN" ;; esac; }

echo "=== readiness: does each dataset have BOTH checkpoints? ==="
READY=""; NOTREADY=""
for DS in $DATASETS; do
    A="$SCRATCH/Output/multibench/$DS/approach5/ablation"
    COND=$(ls -d "$A/${NAME_BASE}_abl${COND_ARM}_m5_base_seed"4?/train_meta.json 2>/dev/null | wc -l)
    BLIND=$(ls -d "$A/${NAME_BASE}_abl${BLIND_ARM}_m5_base_seed"4?/train_meta.json 2>/dev/null | wc -l)
    printf "  %-8s full %d/5   loss_only %d/5" "$DS" "$COND" "$BLIND"
    if [ "$COND" -eq 5 ] && [ "$BLIND" -eq 5 ]; then
        echo "   READY"; READY="$READY $DS"
    else
        echo "   NOT READY"; NOTREADY="$NOTREADY $DS"
    fi
done

if [ -n "${NOTREADY// /}" ]; then
    echo ""
    echo "NOT READY:${NOTREADY}"
    echo "  retrain both arms first, then re-run this script:"
    echo "    DATASETS=\"${NOTREADY# }\" bash pareto_ssl/ablations/jeanzay/launch_2x2_train.sh"
fi

if [ -z "${READY// /}" ]; then
    echo ""
    echo "nothing to submit."
    exit 1
fi

echo ""
echo "=== submitting:${READY} ==="
for DS in $READY; do
    echo ""
    echo "################ $DS ################"
    DATASET="$DS" SEEDS="$SEEDS" STAMP="$STAMP" DRY="$DRY" \
        bash "$SCRIPT_DIR/ablation_2x2_probe.sh" || {
            echo "FAILED on $DS -- stopping so the failure is not buried."; exit 1; }
done

echo ""
echo "submitted the 6-cell ablation for:${READY}"
[ -n "${NOTREADY// /}" ] && { echo "STILL MISSING:${NOTREADY}"; exit 1; }
echo "all three datasets submitted."
echo "when every job has finished, pull the results and run:"
echo "  python3 pareto_ssl/ablations/ablation_2x2_analyze.py <reprobe_${STAMP}_ablation_2x2>"
