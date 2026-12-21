#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && EXP42_DATE=20261221 bash steer_v2/jeanzay/submit_exp42_BC.sh
# Exp42 stages B1 + C on existing Trifeature checkpoints (no training): smoke (20 min) -> 9 critic42 + 9 semgrad42 tasks (<= 1 h each).
set -e
cd "$SCRATCH/icml_v2"; : "${EXP42_DATE:?set EXP42_DATE}"
S=steer_v2/jeanzay/exp42.slurm; T=steer_v2/jeanzay/exp42_tasks; E="--export=ALL,EXP42_DATE=$EXP42_DATE"
n() { echo $(( $(wc -l < "$1") - 1 )); }
sm=$(sbatch --parsable --time=00:30:00 $E,MODE=smoke $S)
c=$(sbatch --parsable --dependency=afterok:$sm --array=0-$(n $T/critic.txt) $E,MODE=critic $S)
g=$(sbatch --parsable --dependency=afterok:$sm --array=0-$(n $T/semgrad.txt) $E,MODE=semgrad $S)
echo "smoke $sm | critic $c | semgrad $g" | tee -a icml_outputs/logs/exp42_jobids.txt
