#!/bin/bash
# NOT PART OF THE DIAGNOSTIC LAUNCH. Run on JEAN-ZAY only after the diagnostic report has been approved:
#   cd $SCRATCH/icml_v2 && EXP36_DATE=<date> bash steer_v2/jeanzay/submit_exp36_train.sh
# 36 trainings (critic steps 1/3/5/10 and annealing palora/none, beta 0.25, x 2 datasets x 3 seeds); evaluations wait for ALL (afterany).
# Interrupted trainings resume from resume.pt: resubmit the same array indices.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP36_DATE:?set EXP36_DATE}"
S=steer_v2/jeanzay/exp36.slurm; T=steer_v2/jeanzay/exp36_tasks
n() { echo $(( $(wc -l < "$T/$1.txt") - 1 )); }
sub() { sbatch --parsable ${3:+--dependency=afterany:$3} --array=0-$(n $1)%${4:-24} --time=$2 --export=ALL,MODE=$1,EXP36_DATE=$EXP36_DATE $S; }
tr=$(sub train 20:00:00 "" 36)
ids="train $tr"
for m in critic_new grad_new dep_new enc_new; do ids="$ids | $m $(sub $m 12:00:00 $tr)"; done
ids="$ids | ds_new $(sub ds_new 20:00:00 $tr)"
echo "$ids" | tee -a icml_outputs/logs/exp36_jobids.txt
