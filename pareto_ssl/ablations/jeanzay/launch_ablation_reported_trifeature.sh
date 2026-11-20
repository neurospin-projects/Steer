#!/bin/bash
# Retrain the Trifeature mechanism ablation AT THE REPORTED CONFIGURATION.
#
# The existing results_ablation_mech tree was trained with --prefs_per_batch 5.
# The paper's Trifeature runs use M=0, i.e. ALL 15 preferences every step
# (run_trifeature_corr.slurm:86; benchmark.py:1352 reads `prefs_per_batch or
# len(simplex_prefs)`). So the published arm is M=15 and the ablation was the _m5
# sibling of it. Everything else already matched flag-for-flag.
#
# This writes a SEPARATE tree, results_ablation_mech_m15, so the old one is left
# intact for comparison and nothing reported is overwritten.
#
# 4 arms x 5 seeds = 20 jobs, ~6 h each.
#   DRY_RUN=1 to print only.  ARMS=... SEEDS=... to restrict.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SLURM="$HERE/run_ablation_reported.slurm"
[ -f "$SLURM" ] || { echo "missing $SLURM"; exit 1; }

ARMS=${ARMS:-"neither loss_only lora_only full"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
PREFS_PER_BATCH=${PREFS_PER_BATCH:-0}

if [ "$PREFS_PER_BATCH" != "0" ]; then
    echo "REFUSING: PREFS_PER_BATCH=$PREFS_PER_BATCH, but the reported Trifeature"
    echo "arm is 0 (= all 15 preferences per step). Set it back to 0, or use the"
    echo "original run_ablation.slurm if you deliberately want the _m5 sibling."
    exit 1
fi

n=0
for arm in $ARMS; do
    for seed in $SEEDS; do
        echo "=== $arm s$seed   M=all15   -> pareto_ssl/results_ablation_mech_m15/_parts/${arm}_s${seed}"
        n=$((n+1))
        [ "${DRY_RUN:-0}" = "1" ] && continue
        ABLATION="$arm" SEED="$seed" PREFS_PER_BATCH="$PREFS_PER_BATCH" \
            sbatch --job-name="tf_ablm15_${arm}_s${seed}" \
                   --export=ALL,ABLATION,SEED,PREFS_PER_BATCH "$SLURM"
    done
done
echo
echo "$n job(s). When they finish, verify BEFORE analysing:"
echo "  python3 pareto_ssl/ablations/reported_config.py --check trifeature \\"
echo "      'pareto_ssl/results_ablation_mech_m15/_parts/*_s4?'"
echo "then probe with:"
echo "  sbatch pareto_ssl/ablations/jeanzay/fixed_readout_trifeature.slurm"
