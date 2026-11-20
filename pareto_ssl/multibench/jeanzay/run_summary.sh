#!/bin/bash
# Summarize probe results on Jean-Zay.
#
# Usage: bash run_summary.sh [--sections final_table|validation|...] [--dataset mosi|humor|mustard] [--no_aggregate]
#
# Examples:
#   bash run_summary.sh
#   bash run_summary.sh --sections final_table
#   bash run_summary.sh --sections validation cka_matrix --aggregate
#   bash run_summary.sh --dataset mosi

SECTIONS="final_table"
DATASET_ARG=""
AGGREGATE="--aggregate_seeds"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sections)   shift; SECTIONS=""; while [[ $# -gt 0 && "$1" != --* ]]; do SECTIONS="$SECTIONS $1"; shift; done ;;
        --dataset)    DATASET_ARG="--dataset $2"; shift 2 ;;
        --no_aggregate) AGGREGATE=""; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

python "$ROOT/pareto_ssl/multibench/summarize_results.py" --arch factorcl_based --sections $SECTIONS $AGGREGATE $DATASET_ARG
