#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && AFTER=<smoke job id> EXP38_DATE=<date> bash steer_v2/jeanzay/submit_exp38.sh
# trainings start only if the smoke succeeded (afterok); evaluations after all trainings (afterany)
set -e
cd "$SCRATCH/icml_v2"; : "${EXP38_DATE:?set EXP38_DATE}"
S=steer_v2/jeanzay/exp38.slurm; T=steer_v2/jeanzay/exp38_tasks
n() { echo $(( $(wc -l < "$T/$1.txt") - 1 )); }
tr=$(sbatch --parsable ${AFTER:+--dependency=afterok:$AFTER} --array=0-$(n train) --time=08:00:00 --export=ALL,MODE=train,EXP38_DATE=$EXP38_DATE $S)
ev=$(sbatch --parsable --dependency=afterany:$tr --array=0-$(n eval)%40 --time=10:00:00 --export=ALL,MODE=eval,EXP38_DATE=$EXP38_DATE $S)
echo "train $tr | eval $ev" | tee -a icml_outputs/logs/exp38_jobids.txt
