#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp49ext.sh      (one array of 3 independent tasks)
set -e
cd "$SCRATCH/icml_v2"
for c in exp48_red128_condmine_s42 exp49c_B_s42; do [ -f "icml_outputs/checkpoints/$c/DONE" ] || { echo "checkpoint $c not found"; exit 1; }; done
j=$(sbatch --parsable steer_v2/jeanzay/exp49ext.slurm)
echo "exp49ext array $j" | tee -a icml_outputs/logs/exp49_jobids.txt
