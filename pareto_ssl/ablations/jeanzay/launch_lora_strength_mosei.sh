#!/bin/bash
# MOSEI LoRA RANK sweep (mosei_multitask, approach 5, decomp_R) -- ONE parameter.
#
#   bash pareto_ssl/ablations/jeanzay/launch_lora_strength_mosei.sh
#   DRY=1 bash ...                                   # print, submit nothing
#   RANKS="16 32" bash ...                           # a subset
#   RANKS="16" SEEDS="42 43 44 45 46" bash ...       # the winner, all seeds
#
# Run from the repo root ($SCRATCH/pareto_ssl_multibench) on a Jean-Zay LOGIN NODE.
#
# The manipulated variable is the adapter rank r, and here it is the ONLY thing that
# changes -- no compensating flag is needed. The reported MOSEI arm has
# lora_alpha = null, so the forward scale is exactly 1.0 independently of r
# (networks.py: scale = alpha/rank if alpha is not None else 1.0). Raising r
# therefore adds adapter directions without touching the amplification, which is
# the clean one-factor version of "make the LoRA stronger".
#
#   r= 4   the reported arm -- ALREADY TRAINED, 5 seeds, skipped by default
#   r= 8   2x capacity
#   r=16   4x
#   r=32   8x
#
# Why this dataset first: the reported MOSEI encoder sits at an achieved
# dW/W of 0.097 (median over layers; mean 0.111, max 0.222), against 1.17-2.01 for
# the reported Trifeature encoder. MOSEI is roughly 14x quieter, and its rank has
# never been varied, so "the adapters were too small to place anything" is a live
# hypothesis here in a way it is not on Trifeature.
#
# lora_lr_mult stays at the reported 10 and is not part of the grid.
#
# `neither` is never re-run: with --ablation neither the encoder is a plain
# TransformerEncoder and the heads are plain, so no A_r/B_r parameter exists and rank
# is a provable no-op. The blind baseline stays the existing 5 seeds under
# Output/multibench/mosei_multitask/approach5/ablation/.
#
# Results land in that same ablation results directory, kept apart by the launcher's
# _r<rank> run-name suffix:
#   ..._lc025_ablfull_r16_base_seed42
# r=4 carries NO suffix, which is why it is skipped by default -- submitting it would
# target the reported run's own directory. Set ALLOW_R4=1 to override.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$HERE/../../multibench/jeanzay/launch_film_fixed.sh"
RANKS=${RANKS:-"8 16 32"}
SEEDS=${SEEDS:-"42"}
ARMS=${ARMS:-"full"}
LAM_CLUB=${LAM_CLUB:-0.25}
LR_MULT=${LR_MULT:-10}
DATASET=${DATASET:-mosei_multitask}
ALLOW_R4=${ALLOW_R4:-0}
DRY=${DRY:-0}

[ -f "$LAUNCHER" ] || { echo "missing launcher: $LAUNCHER"; exit 1; }

n=0
for rank in $RANKS; do
    case "$rank" in (*[!0-9]*|"") echo "bad rank '$rank' -- expected an integer"; exit 1 ;; esac
    if [ "$rank" = "4" ] && [ "$ALLOW_R4" != "1" ]; then
        echo "  skipping r=4: it gets no _r suffix and would write into the reported"
        echo "  run's directory. It is already trained at 5 seeds. ALLOW_R4=1 to force."
        continue
    fi
    for arm in $ARMS; do
        for seed in $SEEDS; do
            set -- --dataset "$DATASET" --approach 5 --method simclr \
                   --film simplex_enc_decomp_R --branches linear \
                   --lam_club "$LAM_CLUB" --ablation "$arm" --seed "$seed" \
                   --lora_rank "$rank" --lora_lr_mult "$LR_MULT"
            if [ "$DRY" = "1" ]; then
                echo "  would run: bash launch_film_fixed.sh $*"
                n=$((n + 1)); continue
            fi
            echo "submitting rank=${rank} arm=${arm} seed=${seed}"
            bash "$LAUNCHER" "$@"
            n=$((n + 1))
        done
    done
done

echo ""
echo "launched ${n} configuration(s) [scale fixed at 1.0, alpha unset] -> Output/multibench/${DATASET}/approach5/ablation/"
echo "watch:    squeue -u \$USER"
echo "strength: python3 pareto_ssl/ablations/lora_strength_report.py \$SCRATCH/Output/multibench/${DATASET}/approach5/ablation"
