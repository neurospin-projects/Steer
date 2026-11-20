#!/bin/bash
# Probe the λ-blind baselines (gmc / comm / factorcl) under the SAME protocol as
# the λ-methods — the fair-comparison protocol:
#
#   probe fitted on the VALID split (never train), C tuned identically,
#   plain top-1 accuracy on test, + Acc2 variants for mosi/mosei.
#
# This is --mode matched. The old CoMM protocol (balanced accuracy, probe fitted
# on the TRAIN split) is NOT computed here — mixing it with the λ-method numbers
# is what made earlier baseline-vs-method tables non-comparable.
#
# Usage: bash launch_probe_baselines.sh [--flag value ...]
#   --dataset  : mosi | humor | mustard | mosei | avmnist | enrico | all | allnew
#                (all = mosi humor mustard; allnew = mosei avmnist enrico)
#   --approach : 1 | 2                              (default: 2)
#   --seed     : int                                (default: 42)
#   --method   : gmc | comm | factorcl | clip | cross_self | all   (default: all)
#   --narrow_c : (flag) legacy 4-point C grid. The wide grid (1e-3..1e4) is now
#                the default: the old one saturated unevenly across methods.
#   --run_tag  : extra tag in the TRAINING dir name, e.g. _pd32 for a
#                width-matched FactorCL trained with --proj_dim 32. Default empty
#                = the original runs. Without this the launcher can only reach
#                <method>_filmnone_base_seed<S> and silently probes the wrong run.
#
# Examples:
#   bash launch_probe_baselines.sh --dataset mosei --method factorcl --seed 42
#   bash launch_probe_baselines.sh --dataset all --method all --seed 42
set -e

DATASET="mosei"
APPROACH="2"
SEED="42"
METHOD_FILTER="all"
RUN_TAG=""
SAVE_Z_DIR="${SAVE_Z_DIR:-}"
PROBE_FIT="${PROBE_FIT:-valid}"   # valid | train | trainval -- same mode as PRISM on this dataset   # set to dump representations (.npz) for offline analysis
# Empty = the shared $SCRATCH/Output/probe tree (historical). Set it to send a new study
# to its own root so it cannot overwrite an earlier study's results for the same run.
PROBE_ROOT="${PROBE_ROOT:-}"
WIDE_C="${WIDE_C:-0}"   # 1 = widened logistic-C grid (1e-3..1e4); reported results use 0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)  DATASET="$2";       shift 2 ;;
        --approach) APPROACH="$2";      shift 2 ;;
        --seed)     SEED="$2";          shift 2 ;;
        --run_tag)  RUN_TAG="$2";       shift 2 ;;
        --wide_c)   WIDE_C="1";         shift 1 ;;   # no-op, kept for old scripts
        --narrow_c) WIDE_C="0";         shift 1 ;;
        # --method accepts one value, several space-separated values, or "all"
        --method)   shift; METHOD_FILTER=""
                    while [[ $# -gt 0 && "$1" != --* ]]; do
                        METHOD_FILTER="$METHOD_FILTER $1"; shift
                    done ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/probe_template.slurm"
MODE="matched"

_submit() {
    local METHOD="$1" DS="$2"
    local TMP
    TMP=$(mktemp /tmp/probe_baseline_XXXXXX.slurm)
    sed -e "s/XX_APPROACH/${APPROACH}/g" \
        -e "s/XX_METHOD/${METHOD}/g" \
        -e "s/XX_DATASET/${DS}/g" \
        -e "s/XX_SEED/${SEED}/g" \
        -e "s/XX_MODE/${MODE}/g" \
        -e "s/XX_MODALITY/both/g" \
        -e "s/XX_FILM/none/g" \
        -e "s/XX_TAG/base/g" \
        -e "s/XX_LORA_TAG/${RUN_TAG}/g" \
        -e "s/XX_WIDE_C/${WIDE_C}/g" \
        -e "s/XX_ARCH_SUFFIX//g" \
        -e "s/XX_LL_SUFFIX//g" \
        -e "s/XX_ENC_SOURCE_APPROACH/${APPROACH}/g" \
        "$TEMPLATE" > "$TMP"
    echo "Submitting ${DS} / ${METHOD}${RUN_TAG} (mode=${MODE}, seed=${SEED})"
    SAVE_Z_DIR="$SAVE_Z_DIR" PROBE_FIT="$PROBE_FIT" PROBE_ROOT="$PROBE_ROOT" sbatch --export=ALL "$TMP"
    rm "$TMP"
}

DATASETS="$DATASET"
[ "$DATASET" = "all" ]    && DATASETS="mosi humor mustard"
[ "$DATASET" = "allnew" ] && DATASETS="mosei avmnist enrico"

for DS in $DATASETS; do
    for M in gmc comm factorcl clip cross_self; do
        if [ "$METHOD_FILTER" = "all" ] || echo " $METHOD_FILTER " | grep -qw "$M"; then
            _submit "$M" "$DS"
        fi
    done
done
