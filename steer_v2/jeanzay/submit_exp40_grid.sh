#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && EXP40_DATE=20261221 bash steer_v2/jeanzay/submit_exp40_grid.sh
# Main grid WITHOUT the gate dependency (user decision 2026-12-21: equivalence shown for every non-K configuration; K / FK
# deferred to train_deferred.txt). Line 0 = F05h (beta 0.5, cap 0.5), the Exp42 reference, first. Evaluations per line.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP40_DATE:?set EXP40_DATE}"
S=steer_v2/jeanzay/exp40.slurm; T=steer_v2/jeanzay/exp40_tasks
n() { echo $(( $(wc -l < "$1") - 1 )); }
sb() { sbatch --parsable "$@"; }
E="--export=ALL,EXP40_DATE=$EXP40_DATE"
tr=$(sb --array=0-$(n $T/train.txt) --time=07:00:00 $E,MODE=train $S)
ids="train $tr | byrun"
for f in $(ls $T/byrun | sort -n); do
  i=${f%.txt}
  ids="$ids $i:$(sb --dependency=afterany:${tr}_$i --array=0-$(n $T/byrun/$f) --time=03:00:00 --job-name=v2_exp40e $E,MODE=byrun,TF=$f $S)"
done
echo "$ids" | tee -a icml_outputs/logs/exp40_jobids.txt
