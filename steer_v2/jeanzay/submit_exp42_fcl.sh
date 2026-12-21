#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && EXP42_DATE=20261221 bash steer_v2/jeanzay/submit_exp42_fcl.sh
# STEER-FactorCL-C1, Trifeature only, seeds 42 / 43 / 44: smoke (checks + dry run, ~30 min) -> 2 GPU tasks (42 + 43 together, 44 alone;
# ~2.6-3.7 h each, limit 6 h) -> per-line monitoring / evaluation (each waits only for its own line, limit 3 h).
# Reference monitoring of STEER V2.0 and NoCLUB (6 tasks) waits only for the smoke. Exp42 cancels nothing else.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP42_DATE:?set EXP42_DATE}"
S=steer_v2/jeanzay/exp42.slurm; T=steer_v2/jeanzay/exp42_tasks; E="--export=ALL,EXP42_DATE=$EXP42_DATE"
n() { echo $(( $(wc -l < "$1") - 1 )); }
sm=$(sbatch --parsable --time=00:45:00 $E,MODE=fcl_smoke $S)
tr=$(sbatch --parsable --dependency=afterok:$sm --array=0-$(n $T/fcl_train.txt) --time=06:00:00 $E,MODE=fcl_train $S)
rf=$(sbatch --parsable --dependency=afterok:$sm --array=0-$(n $T/fcl_ref.txt) --time=01:30:00 $E,MODE=fcl_ref $S)
ids="smoke $sm | train $tr | ref $rf | byrun"
for f in $(ls $T/fcl_byrun | sort -n); do
  i=${f%.txt}
  ids="$ids $i:$(sbatch --parsable --dependency=afterany:${tr}_$i --array=0-$(n $T/fcl_byrun/$f) --time=03:00:00 --job-name=v2_exp42e $E,MODE=fcl_byrun,TF=$f $S)"
done
echo "$ids" | tee -a icml_outputs/logs/exp42_jobids.txt
