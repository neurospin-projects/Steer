#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && EXP45_DATE=20261222 bash steer_v2/jeanzay/submit_exp45.sh
# Exp45 (offline, no training): smoke (30 min) -> 9 removal45 tasks (the semgrad42 checkpoints) + 1 disp45 task.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP45_DATE:?set EXP45_DATE}"
S=steer_v2/jeanzay/exp45.slurm; E="--export=ALL,EXP45_DATE=$EXP45_DATE"
sm=$(sbatch --parsable --time=00:30:00 $E,MODE=smoke $S)
r=$(sbatch --parsable --dependency=afterok:$sm --array=0-8 $E,MODE=removal $S)
d=$(sbatch --parsable --dependency=afterok:$sm --time=01:00:00 $E,MODE=disp $S)
echo "smoke $sm | removal $r | disp $d" | tee -a icml_outputs/logs/exp45_jobids.txt
