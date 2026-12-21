#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && EXP40_DATE=<date> bash steer_v2/jeanzay/submit_exp40.sh
# smoke -> equiv (short matched trajectories) -> equivgate (prespecified training equivalence; exit 1 blocks the grid)
#       -> train (main grid, 2 runs / GPU) -> per-line evaluations (each depends ONLY on its own training line).
# bench and ref (reused references, Exp41 diagnostics) depend only on the smoke job.
# Time limits sized to measured run times (+ margin) so jobs fit before Jean-Zay maintenance windows when possible.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP40_DATE:?set EXP40_DATE}"
S=steer_v2/jeanzay/exp40.slurm; T=steer_v2/jeanzay/exp40_tasks
n() { echo $(( $(wc -l < "$1") - 1 )); }
sb() { sbatch --parsable "$@"; }
E="--export=ALL,EXP40_DATE=$EXP40_DATE"
sm=$(sb --time=02:30:00 $E,MODE=smoke $S)
eq=$(sb --dependency=afterok:$sm --array=0-$(n $T/equiv.txt) --time=01:00:00 $E,MODE=equiv $S)
gt=$(sb --dependency=afterok:$eq --time=00:30:00 $E,MODE=equivgate $S)
tr=$(sb --dependency=afterok:$gt --array=0-$(n $T/train.txt) --time=07:00:00 $E,MODE=train $S)
bn=$(sb --dependency=afterok:$sm --time=00:45:00 $E,MODE=bench $S)
rf=$(sb --dependency=afterok:$sm --array=0-$(n $T/ref.txt) --time=03:00:00 $E,MODE=ref $S)
ids="smoke $sm | equiv $eq | gate $gt | train $tr | bench $bn | ref $rf | byrun"
for f in $(ls $T/byrun | sort -n); do
  i=${f%.txt}
  ids="$ids $i:$(sb --dependency=afterany:${tr}_$i --array=0-$(n $T/byrun/$f) --time=03:00:00 --job-name=v2_exp40e $E,MODE=byrun,TF=$f $S)"
done
echo "$ids" | tee -a icml_outputs/logs/exp40_jobids.txt
