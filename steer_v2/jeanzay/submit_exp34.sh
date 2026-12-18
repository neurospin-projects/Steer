#!/bin/bash
# Run on JEAN-ZAY after the smoke printed "SMOKE OK":  cd $SCRATCH/icml_v2 && EXP34_DATE=<date> bash steer_v2/jeanzay/submit_exp34.sh
# trainings + supervised now; every evaluation waits for ALL trainings to end (afterany: a missing checkpoint is skipped, not fatal)
set -e
cd "$SCRATCH/icml_v2"; : "${EXP34_DATE:?set EXP34_DATE}"
S=steer_v2/jeanzay/exp34.slurm; T=steer_v2/jeanzay/exp34_tasks
n() { echo $(( $(wc -l < "$T/$1.txt") - 1 )); }
tr=$(sbatch --parsable --array=0-$(n train)%24 --time=06:00:00 --export=ALL,MODE=train,EXP34_DATE=$EXP34_DATE $S)
sp=$(sbatch --parsable --array=0-$(n sup)%18 --time=04:00:00 --export=ALL,MODE=sup,EXP34_DATE=$EXP34_DATE $S)
ds=$(sbatch --parsable --dependency=afterany:$tr --array=0-$(n ds)%24 --time=20:00:00 --export=ALL,MODE=ds,EXP34_DATE=$EXP34_DATE $S)
en=$(sbatch --parsable --dependency=afterany:$tr --array=0-$(n enc)%24 --time=06:00:00 --export=ALL,MODE=enc,EXP34_DATE=$EXP34_DATE $S)
dg=$(sbatch --parsable --dependency=afterany:$tr --array=0-$(n diag)%24 --time=10:00:00 --export=ALL,MODE=diag,EXP34_DATE=$EXP34_DATE $S)
gr=$(sbatch --parsable --dependency=afterany:$tr --array=0-$(n grad)%12 --time=04:00:00 --export=ALL,MODE=grad,EXP34_DATE=$EXP34_DATE $S)
echo "train $tr | sup $sp | ds $ds | enc $en | diag $dg | grad $gr" | tee -a icml_outputs/logs/exp34_jobids.txt
