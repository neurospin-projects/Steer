#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp48.sh
# Exp48: 2 independent tasks (one per architecture), 4 configurations in total; no other experiment is submitted.
set -e
cd "$SCRATCH/icml_v2"
j=$(sbatch --parsable --array=0-1 steer_v2/jeanzay/exp48.slurm)
echo "exp48 array $j (0-1)" | tee -a icml_outputs/logs/exp48_jobids.txt
