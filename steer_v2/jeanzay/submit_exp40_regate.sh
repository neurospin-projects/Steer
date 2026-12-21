#!/bin/bash
# Run on JEAN-ZAY after the first gate failed:  cd $SCRATCH/icml_v2 && EXP40_DATE=<same date> bash steer_v2/jeanzay/submit_exp40_regate.sh
# 4 TF32-off reference reruns (equivp) -> second gate (equiv40 --floor perturb) -> main grid -> per-line evaluations.
# Smoke, equiv, ref and bench are NOT resubmitted (already done).
set -e
cd "$SCRATCH/icml_v2"; : "${EXP40_DATE:?set EXP40_DATE}"
S=steer_v2/jeanzay/exp40.slurm; T=steer_v2/jeanzay/exp40_tasks
n() { echo $(( $(wc -l < "$1") - 1 )); }
sb() { sbatch --parsable "$@"; }
E="--export=ALL,EXP40_DATE=$EXP40_DATE"
ep=$(sb --array=0-$(n $T/equivp.txt) --time=01:00:00 $E,MODE=equivp $S)
gt=$(sb --dependency=afterok:$ep --time=00:30:00 $E,MODE=equivgate2 $S)
tr=$(sb --dependency=afterok:$gt --array=0-$(n $T/train.txt) --time=07:00:00 $E,MODE=train $S)
ids="equivp $ep | gate2 $gt | train $tr | byrun"
for f in $(ls $T/byrun | sort -n); do
  i=${f%.txt}
  ids="$ids $i:$(sb --dependency=afterany:${tr}_$i --array=0-$(n $T/byrun/$f) --time=03:00:00 --job-name=v2_exp40e $E,MODE=byrun,TF=$f $S)"
done
echo "$ids" | tee -a icml_outputs/logs/exp40_jobids.txt
