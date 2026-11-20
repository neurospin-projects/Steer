#!/bin/bash
# Launch multi-seed training for the final comparison:
#   - LoRA-curve fix3  (approach 4, simclr, film=proj, branches=curve, fix=fix3)
#   - FactorCL vanilla (approach 2, film=none)
#   - CoMM             (approach 2, film=none)
#   - GMC              (approach 2, film=none)
#
# Usage: bash launch_multiseed_final.sh [--seeds "42 43 44 45 46"] [--dataset all|mosi|humor|mustard]
#
# Examples:
#   bash launch_multiseed_final.sh
#   bash launch_multiseed_final.sh --seeds "42 43 44 45 46" --dataset all
#   bash launch_multiseed_final.sh --seeds "42 43 44 45 46" --dataset mustard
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

echo "=== Launching training for seeds: $SEEDS | dataset: $DATASET | fix: $FIX_FILTER | rank: $LORA_RANK ==="

for SEED in $SEEDS; do
    echo "--- Seed $SEED ---"

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "fix3" ]; then
        echo "  [fix3] LoRA-curve fix3 (approach 4, simclr, proj)"
        bash "$SCRIPT_DIR/launch_film_fixed.sh" --dataset "$DATASET" --approach 4 --method simclr --film proj --branches curve --fix fix3 --seed "$SEED" --lora_rank "$LORA_RANK"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "fix6" ]; then
        echo "  [fix6] LoRA-curve fix6 = fix3 + curve regularization"
        bash "$SCRIPT_DIR/launch_film_fixed.sh" --dataset "$DATASET" --approach 4 --method simclr --film proj --branches curve --fix fix6 --seed "$SEED" --lora_rank "$LORA_RANK"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "fix7" ]; then
        echo "  [fix7] LoRA-curve fix7 = fix3 + LoRA subspace orthogonality"
        bash "$SCRIPT_DIR/launch_film_fixed.sh" --dataset "$DATASET" --approach 4 --method simclr --film proj --branches curve --fix fix7 --seed "$SEED" --lora_rank "$LORA_RANK"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "factorcl" ]; then
        echo "  [factorcl] FactorCL vanilla (approach 2)"
        bash "$SCRIPT_DIR/launch_film_fixed.sh" --dataset "$DATASET" --approach 2 --method factorcl --seed "$SEED"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "comm" ]; then
        echo "  [comm] CoMM (approach 2)"
        bash "$SCRIPT_DIR/launch_film_fixed.sh" --dataset "$DATASET" --approach 2 --method comm --seed "$SEED"
    fi

    if [ "$FIX_FILTER" = "all" ] || [ "$FIX_FILTER" = "gmc" ]; then
        echo "  [gmc] GMC (approach 2)"
        bash "$SCRIPT_DIR/launch_film_fixed.sh" --dataset "$DATASET" --approach 2 --method gmc --seed "$SEED"
    fi
done

echo "=== Done submitting. Seeds: $(echo $SEEDS | wc -w) | fix: $FIX_FILTER | rank: $LORA_RANK | dataset: $DATASET ==="
