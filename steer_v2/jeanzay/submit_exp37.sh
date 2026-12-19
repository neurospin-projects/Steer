#!/bin/bash
# Run on JEAN-ZAY after the smoke printed "SMOKE OK":  cd $SCRATCH/icml_v2 && EXP37_DATE=<date> bash steer_v2/jeanzay/submit_exp37.sh
# Stage 0 (now): residual targets + predictor validation (prep), covariance calibration (calib), routing verification (verify).
# Stage 1 (afterok stage 0): all trainings -- residual arms self-skip if the prespecified gate failed; gamma read from calib.
# Stage 2 (afterany stage 1): per-model evaluations (new models + references, re-evaluated in the Exp37 tree).
set -e
cd "$SCRATCH/icml_v2"; : "${EXP37_DATE:?set EXP37_DATE}"
S=steer_v2/jeanzay/exp37.slurm; T=steer_v2/jeanzay/exp37_tasks
n() { echo $(( $(wc -l < "$T/$1.txt") - 1 )); }
sub() { sbatch --parsable ${3:+--dependency=$3} --array=0-$(n $1)%${4:-40} --time=$2 --export=ALL,MODE=$1,EXP37_DATE=$EXP37_DATE $S; }
D0=${AFTER:+afterok:$AFTER}     # AFTER=<smoke job id>: stage 0 starts only if the smoke succeeded
p=$(sub prep 06:00:00 "$D0"); c=$(sub calib 03:00:00 "$D0")
v=$(sbatch --parsable ${D0:+--dependency=$D0} --time=01:00:00 --export=ALL,MODE=verify,EXP37_DATE=$EXP37_DATE $S)
tt=$(sub train_trif 20:00:00 "afterok:$p:$c" 81); tr=$(sub train_real 20:00:00 "afterok:$p:$c" 162)
et=$(sub eval_trif 20:00:00 "afterany:$tt"); er=$(sub eval_real 20:00:00 "afterany:$tr")
echo "prep $p | calib $c | verify $v | train_trif $tt | train_real $tr | eval_trif $et | eval_real $er" | tee -a icml_outputs/logs/exp37_jobids.txt
