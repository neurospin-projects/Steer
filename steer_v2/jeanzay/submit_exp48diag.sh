#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp48diag.sh      (one evaluation job, no training)
set -e
cd "$SCRATCH/icml_v2"
echo "exp48diag job $(sbatch --parsable steer_v2/jeanzay/exp48diag.slurm)" | tee -a icml_outputs/logs/exp48_jobids.txt
