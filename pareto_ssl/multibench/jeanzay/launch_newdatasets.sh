#!/bin/bash
# Submit full production runs for the newly-added datasets across 5 seeds.
#
# Per-dataset EPOCH budgets are generous CAPS, not targets — "converged" means the
# loss/total curve has plateaued (watch it, see below), not "trained to the cap".
#   avmnist : 100  (55k samples -> ~430 steps/epoch, converges early)
#   mosei   : 200  (~16k samples)
#   enrico  : 250  (~900 train samples -> ~7 steps/epoch; loss plateaus ~250)
#
# Usage (run from this jeanzay/ dir on Jean-Zay):
#   bash launch_newdatasets.sh                 # all 3 datasets, seeds 42-46
#   bash launch_newdatasets.sh avmnist         # one dataset, seeds 42-46
#   SEEDS="42" bash launch_newdatasets.sh enrico   # one dataset, one seed
LOGDIR="$SCRATCH/Output/logs"
mkdir -p "$LOGDIR"

declare -A EP=( [avmnist]=100 [mosei]=200 [enrico]=250 )
SEEDS="${SEEDS:-42 43 44 45 46}"
DATASETS="${*:-avmnist mosei enrico}"

for DS in $DATASETS; do
    E="${EP[$DS]:-100}"
    for S in $SEEDS; do
        JOB="mb_${DS}_ap4_simclr_s${S}"
        echo "sbatch $JOB (epochs=$E)"
        sbatch -J "$JOB" -o "${LOGDIR}/${JOB}_%j.out" -e "${LOGDIR}/${JOB}_%j.err" \
            --export=ALL,DATASET=${DS},SEED=${S},EPOCHS=${E} run_dataset.slurm
    done
done
