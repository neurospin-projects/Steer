#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp48cross.sh      (one evaluation job, no training)
set -e
cd "$SCRATCH/icml_v2"
echo "exp48cross job $(sbatch --parsable steer_v2/jeanzay/exp48cross.slurm)" | tee -a icml_outputs/logs/exp48_jobids.txt
