#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && EXP43_DATE=20261222 bash steer_v2/jeanzay/submit_exp43.sh
# Exp43 pilot (seed 42, Trifeature only): verify (~10 min) -> Stage A (~50-70 min, limit 1h45) -> Stage A evaluation (limit 45 min)
# and, in parallel, the two Stage B arms (each ~10 min training + ~35 min of its own evaluation, limit 1h15). Each evaluation waits only for its own run.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP43_DATE:?set EXP43_DATE}"
S=steer_v2/jeanzay/exp43.slurm; E="--export=ALL,EXP43_DATE=$EXP43_DATE"
v=$(sbatch --parsable --time=00:30:00 $E,MODE=verify $S)
a=$(sbatch --parsable --dependency=afterok:$v --time=01:45:00 $E,MODE=stageA $S)
ea=$(sbatch --parsable --dependency=afterok:$a --time=00:45:00 $E,MODE=evalA $S)
bc=$(sbatch --parsable --dependency=afterok:$a --time=01:15:00 $E,MODE=stageB,ARM=control $S)
bh=$(sbatch --parsable --dependency=afterok:$a --time=01:15:00 $E,MODE=stageB,ARM=hsic $S)
echo "verify $v | stageA $a | evalA $ea | stageB_control $bc | stageB_hsic $bh" | tee -a icml_outputs/logs/exp43_jobids.txt
