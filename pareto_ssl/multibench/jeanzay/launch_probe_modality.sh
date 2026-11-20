#!/bin/bash
# Probe vision-only, text-only, and shared-only heads.
# Runs for FactorCL none wv2_hlr5 and SimCLR none base on the given dataset.
# Produces: probe_validation_vision.json, probe_validation_text.json, probe_validation_shared.json
#
# Usage: bash launch_probe_modality.sh <dataset> <approach> <seed>
set -e

DATASET="${1:-humor}"
APPROACH="${2:-2}"
SEED="${3:-42}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/probe_template.slurm"

_submit() {
    local METHOD=$1 FILM=$2 TAG=$3 MODALITY=$4
    local MODE="validation"
    local TMP=$(mktemp /tmp/probe_mod_XXXXXX.slurm)
    sed -e "s/XX_APPROACH/${APPROACH}/g" \
        -e "s/XX_METHOD/${METHOD}/g" \
        -e "s/XX_DATASET/${DATASET}/g" \
        -e "s/XX_SEED/${SEED}/g" \
        -e "s/XX_MODE/${MODE}/g" \
        -e "s/XX_MODALITY/${MODALITY}/g" \
        -e "s/XX_FILM/${FILM}/g" \
        -e "s/XX_TAG/${TAG}/g" \
        -e "s/XX_ENC_SOURCE_APPROACH/${APPROACH}/g" \
        "$TEMPLATE" > "$TMP"
    sbatch "$TMP"
    rm "$TMP"
}

for MODALITY in vision text shared_vision shared_text unique_vision unique_text; do
    _submit factorcl_warmup         none wv2_hlr5 $MODALITY
    _submit simclr_single_per_batch none base     $MODALITY
done
