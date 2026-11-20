#!/bin/bash
# Probe multi-seed final comparison results (mirrors launch_multiseed_final.sh).
#   - LoRA-curve fix3  (approach 4, simclr, film=proj, branches=curve, fix=fix3) → mode=validation
#   - FactorCL vanilla (approach 2, film=none) → mode=fixed
#   - CoMM             (approach 2, film=none) → mode=fixed
#   - GMC              (approach 2, film=none) → mode=fixed
#
# Usage: bash launch_probe_multiseed_final.sh [--seeds "42 43 44 45 46"] [--dataset all|mosi|humor|mustard]
#
# Examples:
#   bash launch_probe_multiseed_final.sh
#   bash launch_probe_multiseed_final.sh --seeds "42 43 44 45 46"
#   bash launch_probe_multiseed_final.sh --seeds "42 43 44 45 46" --dataset mustard
set -e

SEEDS="42 43 44 45 46"
DATASET="all"
LORA_RANK="4"
FIX_FILTER="all"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seeds)      SEEDS="$2";      shift 2 ;;
        --dataset)    DATASET="$2";    shift 2 ;;
        --lora_rank)  LORA_RANK="$2";  shift 2 ;;
        --fix)        FIX_FILTER="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Launching probes for seeds: $SEEDS | dataset: $DATASET | fix: $FIX_FILTER | rank: $LORA_RANK ==="

for SEED in $SEEDS; do
    echo "--- Seed $SEED ---"

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "fix3" ]; then
        echo "  [fix3] LoRA-curve fix3 probe (validation_cv)"
        bash "$SCRIPT_DIR/launch_probe_film_fixed.sh" --dataset "$DATASET" --approach 4 --method simclr --film proj --branches curve --fix fix3 --seed "$SEED" --mode validation_cv --lora_rank "$LORA_RANK"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "fix6" ]; then
        echo "  [fix6] LoRA-curve fix6 probe (validation_cv)"
        bash "$SCRIPT_DIR/launch_probe_film_fixed.sh" --dataset "$DATASET" --approach 4 --method simclr --film proj --branches curve --fix fix6 --seed "$SEED" --mode validation_cv --lora_rank "$LORA_RANK"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "fix7" ]; then
        echo "  [fix7] LoRA-curve fix7 probe (validation_cv)"
        bash "$SCRIPT_DIR/launch_probe_film_fixed.sh" --dataset "$DATASET" --approach 4 --method simclr --film proj --branches curve --fix fix7 --seed "$SEED" --mode validation_cv --lora_rank "$LORA_RANK"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "factorcl" ]; then
        echo "  [factorcl] FactorCL vanilla probe (mode=fixed)"
        bash "$SCRIPT_DIR/launch_probe_film_fixed.sh" --dataset "$DATASET" --approach 2 --method factorcl --seed "$SEED" --mode fixed
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "comm" ]; then
        echo "  [comm] CoMM probe (mode=fixed)"
        bash "$SCRIPT_DIR/launch_probe_film_fixed.sh" --dataset "$DATASET" --approach 2 --method comm --seed "$SEED" --mode fixed
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "gmc" ]; then
        echo "  [gmc] GMC probe (mode=fixed)"
        bash "$SCRIPT_DIR/launch_probe_film_fixed.sh" --dataset "$DATASET" --approach 2 --method gmc --seed "$SEED" --mode fixed
    fi
done

echo "=== Done submitting. Seeds: $(echo $SEEDS | wc -w) | fix: $FIX_FILTER | rank: $LORA_RANK | dataset: $DATASET ==="
