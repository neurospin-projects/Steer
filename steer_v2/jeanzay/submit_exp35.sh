#!/bin/bash
# Run on JEAN-ZAY after the smoke printed "SMOKE OK":  cd $SCRATCH/icml_v2 && EXP35_DATE=<date> bash steer_v2/jeanzay/submit_exp35.sh
# existing-checkpoint diagnostics + Trifeature reference + trainings start now; new-model diagnostics wait for ALL trainings (afterany)
set -e
cd "$SCRATCH/icml_v2"; : "${EXP35_DATE:?set EXP35_DATE}"
S=steer_v2/jeanzay/exp35.slurm; T=steer_v2/jeanzay/exp35_tasks
n() { echo $(( $(wc -l < "$T/$1.txt") - 1 )); }
sub() { sbatch --parsable ${3:+--dependency=afterany:$3} --array=0-$(n $1)%${4:-24} --time=$2 --export=ALL,MODE=$1,EXP35_DATE=$EXP35_DATE $S; }
tr=$(sub train 20:00:00 "" 30)
ids="train $tr"
for m in synth grad_existing dep_existing enc_existing diag_existing; do ids="$ids | $m $(sub $m 12:00:00)"; done
ids="$ids | ds_existing $(sub ds_existing 20:00:00)"
ids="$ids | signal $(sbatch --parsable --time=01:00:00 --export=ALL,MODE=signal,EXP35_DATE=$EXP35_DATE $S)"
for m in grad_new dep_new enc_new diag_new; do ids="$ids | $m $(sub $m 12:00:00 $tr)"; done
ids="$ids | ds_new $(sub ds_new 20:00:00 $tr)"
echo "$ids" | tee -a icml_outputs/logs/exp35_jobids.txt
