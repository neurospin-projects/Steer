#!/bin/bash
# Launch probe jobs for MultiBench Pareto-SSL on Jean-Zay.
#
# Experiment index:
#   1  — approach 1, simclr, mosi
#   2  — approach 1, simclr, humor
#   3  — approach 1, factorcl, mosi
#   4  — approach 1, factorcl, humor
#   5  — approach 2, simclr, mosi
#   6  — approach 2, simclr, humor
#   7  — approach 2, factorcl, mosi
#   8  — approach 2, factorcl, humor
#   9  — approach 3, simclr, mosi
#  10  — approach 3, simclr, humor
#  11  — approach 3, factorcl, mosi
#  12  — approach 3, factorcl, humor
#
# Each experiment submits: validation + fewshot, for each film_mode in FILM_MODES.
#
# Usage:
#   bash launch_probe.sh 5 6 7 8
#   bash launch_probe.sh 1 2 3 4 5 6 7 8

EXPERIMENTS="${@:-1 2 3 4 5 6 7 8}"
SEED=42
FILM_MODES="none token full"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/probe_template.slurm"

_submit() {
    local APPROACH=$1 METHOD=$2 DATASET=$3 MODE=$4 FILM=$5 TAG=${6:-base}
    local ENC_SRC=$APPROACH
    [ "$APPROACH" -eq 3 ] && ENC_SRC=2
    local TMP=$(mktemp /tmp/probe_XXXXXX.slurm)
    sed -e "s/XX_APPROACH/${APPROACH}/g" \
        -e "s/XX_METHOD/${METHOD}/g" \
        -e "s/XX_DATASET/${DATASET}/g" \
        -e "s/XX_SEED/${SEED}/g" \
        -e "s/XX_MODE/${MODE}/g" \
        -e "s/XX_MODALITY/both/g" \
        -e "s/XX_FILM/${FILM}/g" \
        -e "s/XX_TAG/${TAG}/g" \
        -e "s/XX_ENC_SOURCE_APPROACH/${ENC_SRC}/g" \
        "$TEMPLATE" > "$TMP"
    sbatch "$TMP"
    rm "$TMP"
}

for FILM in $FILM_MODES; do
    for MODE in validation fewshot; do
        echo "$EXPERIMENTS" | grep -qw "1"  && _submit 1 simclr_single_per_batch mosi  $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "2"  && _submit 1 simclr_single_per_batch humor $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "3"  && _submit 1 factorcl_warmup         mosi  $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "4"  && _submit 1 factorcl_warmup         humor $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "5"  && _submit 2 simclr_single_per_batch mosi  $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "6"  && _submit 2 simclr_single_per_batch humor $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "7"  && _submit 2 factorcl_warmup         mosi  $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "8"  && _submit 2 factorcl_warmup         humor $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "9"  && _submit 3 simclr_single_per_batch mosi  $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "10" && _submit 3 simclr_single_per_batch humor $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "11" && _submit 3 factorcl_warmup         mosi  $MODE $FILM
        echo "$EXPERIMENTS" | grep -qw "12" && _submit 3 factorcl_warmup         humor $MODE $FILM
    done
done
