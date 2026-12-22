#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && EXP44_DATE=20261222 bash steer_v2/jeanzay/submit_exp44.sh
# Exp44 pilot (seed 42): both arms start immediately (initial critic fit on the real Exp27 representations + reliability gate;
# club arm stops at step 0 if the gate fails), then each arm's own evaluation (afterok on ITS training only).
set -e
cd "$SCRATCH/icml_v2"; : "${EXP44_DATE:?set EXP44_DATE}"
S=steer_v2/jeanzay/exp44.slurm; E="--export=ALL,EXP44_DATE=$EXP44_DATE"
tc=$(sbatch --parsable --time=01:30:00 $E,MODE=train,ARM=control $S)
tk=$(sbatch --parsable --time=01:30:00 $E,MODE=train,ARM=club $S)
ec=$(sbatch --parsable --dependency=afterok:$tc --time=01:15:00 $E,MODE=eval,ARM=control $S)
ek=$(sbatch --parsable --dependency=afterok:$tk --time=01:15:00 $E,MODE=eval,ARM=club $S)
echo "train_control $tc | train_club $tk | eval_control $ec | eval_club $ek" | tee -a icml_outputs/logs/exp44_jobids.txt
