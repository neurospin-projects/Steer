#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && AFTER=<smoke job id> EXP39_DATE=<date> bash steer_v2/jeanzay/submit_exp39.sh
# 81 trainings (72 Exp39 arms + 9 UR-FUNNY specialists) start only if the smoke job succeeded (afterok); each model's evaluations wait only for
# its own training task (submit_exp39_evals.sh). Interrupted trainings resume from resume.pt: resubmit the same array indices with MODE=train.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP39_DATE:?set EXP39_DATE}"
S=steer_v2/jeanzay/exp39.slurm; T=steer_v2/jeanzay/exp39_tasks
n() { echo $(( $(wc -l < "$T/$1.txt") - 1 )); }
sub() { sbatch --parsable ${3:+--dependency=$3} --array=0-$(n $1)%${4:-40} --time=$2 --export=ALL,MODE=$1,EXP39_DATE=$EXP39_DATE $S; }
tr=$(sub train 20:00:00 "${AFTER:+afterok:$AFTER}" 81)
echo "train $tr" | tee -a icml_outputs/logs/exp39_jobids.txt
TR=$tr bash steer_v2/jeanzay/submit_exp39_evals.sh          # per-model evaluations, each depends only on its own training task
