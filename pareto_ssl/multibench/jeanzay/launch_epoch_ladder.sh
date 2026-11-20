#!/bin/bash
# Probe PRISM's per-epoch checkpoints to settle whether 200 epochs is enough.
#
# WHY: the professor's point -- a model trained on a FAMILY of representations may
# need longer than one trained on a single objective. The training loss is flat by
# epoch 200 (last-50-epoch slope -0.0001, and loss/total ticks UP from 2.0185 at
# ep180 to 2.0317 at ep200), but a flat SSL loss does not prove a flat downstream
# AUC. The epoch checkpoints already exist, so this costs probing only -- no
# retraining.
#
# One job PER EPOCH, not one glob over all of them: task_lambda_probe keys its
# curves on the training seed, so globbing several epochs at once would make five
# ep0020 runs and five ep0200 runs collide on the same five keys.
#
# Each dump carries the full test curve (--test_all_lam), so consensus_test_table.py
# can be run on each epoch afterwards and the consensus-lambda AUC plotted vs epoch.
#
# Usage:
#   bash launch_epoch_ladder.sh
#   EPOCHS="0100 0200" READOUT=none bash launch_epoch_ladder.sh
set -e

EPOCHS=${EPOCHS:-"0020 0040 0060 0080 0100 0120 0140 0160 0180 0200"}
READOUT=${READOUT:-dim}
LC=${LC:-lc05}
RUNGLOB="$SCRATCH/Output/multibench/mosei/approach5/*filmsimplex_enc_decomp_R*_${LC}_base_seed*"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# The epoch dirs hold only the six .pth files. _load_models reads train_meta.json
# when present and falls back to the CLI shapes when absent; copying the parent's
# meta in removes any doubt that ep0200 is rebuilt exactly like the final run.
for R in $RUNGLOB; do
    for E in $EPOCHS; do
        D="$R/checkpoints/ep${E}"
        if [ -d "$D" ] && [ ! -f "$D/train_meta.json" ] && [ -f "$R/train_meta.json" ]; then
            cp "$R/train_meta.json" "$D/train_meta.json"
        fi
    done
done

n=0
for E in $EPOCHS; do
    G="${RUNGLOB}/checkpoints/ep${E}"
    c=$(ls -d $G 2>/dev/null | wc -l)
    if [ "$c" -eq 0 ]; then
        echo "  skip ep${E}: no checkpoint dirs matched"
        continue
    fi
    echo "  submit ep${E}  (${c} seeds)"
    RUNS="$G" DATASET=mosei_multitask APPROACH=5 FILM=simplex_enc_decomp_R \
        READOUT="$READOUT" ENC_DIM=40 PROJ_DIM=64 EVAL_TEST=1 TEST_ALL_LAM=1 \
        OUT="$SCRATCH/Output/ladder/testgrid_${LC}_${READOUT}_ep${E}.json" \
        sbatch --job-name="ladder_ep${E}" "$SCRIPT_DIR/task_lambda_probe.slurm"
    n=$((n+1))
done
echo ""
echo "  submitted $n job(s) -> \$SCRATCH/Output/ladder/testgrid_${LC}_${READOUT}_ep*.json"
echo "  then locally: python3 pareto_ssl/multibench/epoch_ladder_table.py <pulled dir>"
