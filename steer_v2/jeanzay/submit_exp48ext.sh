#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp48ext.sh
# Exp48 extension: ONE job = configurations E and F in parallel; nothing else is submitted.
set -e
cd "$SCRATCH/icml_v2"
j=$(sbatch --parsable steer_v2/jeanzay/exp48ext.slurm)
echo "exp48ext job $j" | tee -a icml_outputs/logs/exp48_jobids.txt
