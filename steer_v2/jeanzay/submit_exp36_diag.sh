#!/bin/bash
# Run on JEAN-ZAY after the smoke printed "SMOKE OK":  cd $SCRATCH/icml_v2 && EXP36_DATE=<date> bash steer_v2/jeanzay/submit_exp36_diag.sh
# Phase A/B/E DIAGNOSTICS ONLY (frozen existing checkpoints; no training). The training grid is submit_exp36_train.sh, after approval.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP36_DATE:?set EXP36_DATE}"
S=steer_v2/jeanzay/exp36.slurm; T=steer_v2/jeanzay/exp36_tasks
n() { echo $(( $(wc -l < "$T/$1.txt") - 1 )); }
ids="critic $(sbatch --parsable --array=0-$(n critic) --time=10:00:00 --export=ALL,MODE=critic,EXP36_DATE=$EXP36_DATE $S)"
ids="$ids | anneal $(sbatch --parsable --array=0-$(n anneal) --time=06:00:00 --export=ALL,MODE=anneal,EXP36_DATE=$EXP36_DATE $S)"
ids="$ids | schedules $(sbatch --parsable --time=01:00:00 --export=ALL,MODE=schedules,EXP36_DATE=$EXP36_DATE $S)"
ids="$ids | verify $(sbatch --parsable --time=01:00:00 --export=ALL,MODE=verify,EXP36_DATE=$EXP36_DATE $S)"
echo "$ids" | tee -a icml_outputs/logs/exp36_jobids.txt
