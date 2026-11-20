#!/bin/bash
# Trifeature LoRA RANK sweep -- ONE manipulated parameter.
#
#   bash pareto_ssl/ablations/jeanzay/launch_lora_strength_trifeature.sh
#   DRY=1 bash ...                                     # print, submit nothing
#   RANKS="16 32" bash ...                             # a subset
#   STAGE=test RANKS="16" SEEDS="42 43 44 45 46" bash ...    # the winner, on test
#   EPOCHS=2 SEEDS=42 RANKS=8 bash ...                 # smoke
#
# Run from $SCRATCH/pareto_ssl_multibench on a Jean-Zay LOGIN NODE.
#
# The manipulated variable is the adapter rank r -- how many directions lambda can
# move the encoder weights along. Everything else is held at the reported Trifeature
# arm, INCLUDING the effective forward scale: alpha_enc is derived as 2*r so that
# alpha/r stays 2.0 at every rank, which is the reported arm's value. Holding alpha
# fixed instead would quarter the scale from r=4 to r=32 and confound capacity with
# strength. lora_lr_mult stays at 10.
#
#   r= 4   the reported arm, re-run inside this sweep as the reference point
#   r= 8   2x capacity
#   r=16   4x
#   r=32   8x
#
# r=4 is re-run rather than read from results_ablation_mech because that tree was
# evaluated on TEST while STAGE=sweep evaluates on VAL -- the reference has to come
# from the same protocol as the rows it is compared against.
#
# `neither` is never re-run: with --ablation neither the encoder is a plain
# AlexNetEncoder and the heads are plain, so no A_r/B_r parameter exists and rank is
# a provable no-op. The blind baseline stays results_ablation_mech/_parts/neither_s*,
# and only the STAGE=test rows are comparable to it.
#
# Achieved strength (which is what the accuracy table must be read behind):
#   python3 pareto_ssl/ablations/lora_strength_report.py pareto_ssl/results_ablation_lora_strength
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RANKS=${RANKS:-"4 8 16 32"}
SEEDS=${SEEDS:-"42 43 44"}
ARMS=${ARMS:-"full"}
STAGE=${STAGE:-sweep}
EPOCHS=${EPOCHS:-100}
LR_MULT=${LR_MULT:-10}
DRY=${DRY:-0}
EVAL_SPLIT=$([ "$STAGE" = "test" ] && echo test || echo val)

n=0
for rank in $RANKS; do
    case "$rank" in (*[!0-9]*|"") echo "bad rank '$rank' -- expected an integer"; exit 1 ;; esac
    alpha=$((2 * rank))              # pins alpha/r = 2.0, the reported arm's scale
    TAG="r${rank}"
    for arm in $ARMS; do
        for seed in $SEEDS; do
            OUT="pareto_ssl/results_ablation_lora_strength/${STAGE}/_parts/${TAG}_${arm}_s${seed}"
            if [ "$DRY" = "1" ]; then
                echo "  would submit r=${rank} alpha_enc=${alpha} (scale $((alpha / rank)).0) lr_mult=${LR_MULT} arm=${arm} seed=${seed} eval=${EVAL_SPLIT} -> $OUT"
                n=$((n + 1)); continue
            fi
            echo "submitting ${TAG} arm=${arm} seed=${seed} eval=${EVAL_SPLIT}"
            RANK="$rank" ALPHA_ENC="$alpha" LR_MULT="$LR_MULT" ABLATION="$arm" SEED="$seed" \
                EPOCHS="$EPOCHS" EVAL_SPLIT="$EVAL_SPLIT" TAG="$TAG" STAGE="$STAGE" \
                sbatch --job-name="tf_lrank_${TAG}_${arm}_s${seed}" \
                       --export=ALL,RANK,ALPHA_ENC,LR_MULT,ABLATION,SEED,EPOCHS,EVAL_SPLIT,TAG,STAGE \
                       "$HERE/lora_strength_trifeature.slurm"
            n=$((n + 1))
        done
    done
done

echo ""
echo "submitted ${n} job(s) [stage=${STAGE}, eval on ${EVAL_SPLIT}, alpha/r pinned at 2.0]"
echo "  -> pareto_ssl/results_ablation_lora_strength/${STAGE}/_parts"
echo "watch:    squeue -u \$USER"
echo "strength: python3 pareto_ssl/ablations/lora_strength_report.py pareto_ssl/results_ablation_lora_strength"
