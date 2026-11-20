#!/bin/bash
# Submit the mechanism ablation: 5 arms x 5 seeds = 25 jobs on tri15_corr00.
#
#   bash pareto_ssl/trifeature/jeanzay/launch_ablation.sh              # all 5 arms
#   ARMS="full lora_only" bash ...                                     # a subset
#   SEEDS="42" bash ...                                                # one seed (smoke)
#   EPOCHS=2 SEEDS=42 ARMS=full bash ...                               # quick check
#
# Run from $SCRATCH/pareto_ssl_multibench on a Jean-Zay LOGIN NODE.
#
# Why all five: `neither` and `loss_only` are provably identical (see
# PROOF_loss_weighting_collapses.md), and running both demonstrates that collapse
# empirically rather than only asserting it. `neither` additionally calibrates the
# dim read-out's own lambda-spread, which is the floor the conditioned arms must beat.

set -e

ARMS="${ARMS:-neither loss_only lora_only full unconditioned_lora}"
SEEDS="${SEEDS:-42 43 44 45 46}"
EPOCHS="${EPOCHS:-100}"
HERE="$(cd "$(dirname "$0")" && pwd)"

n=0
for arm in ${ARMS}; do
    for seed in ${SEEDS}; do
        echo "submitting arm=${arm} seed=${seed} epochs=${EPOCHS}"
        ABLATION="${arm}" SEED="${seed}" EPOCHS="${EPOCHS}" \
            sbatch --job-name="tf_abl_${arm}_s${seed}" "${HERE}/run_ablation.slurm"
        n=$((n + 1))
    done
done

echo ""
echo "submitted ${n} jobs"
echo "watch:     squeue -u \$USER"
echo "aggregate: python pareto_ssl/trifeature/ablation_aggregate.py pareto_ssl/results_ablation_mech"
