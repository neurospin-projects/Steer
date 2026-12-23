#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp49.sh      (one job: configurations A, B, C, D and their evaluations)
set -e
cd "$SCRATCH/icml_v2"
[ -f icml_outputs/checkpoints/exp48_red128_condmine_s42/DONE ] || { echo "Exp48 F checkpoint not found"; exit 1; }
j=$(sbatch --parsable steer_v2/jeanzay/exp49.slurm)
echo "exp49 job $j" | tee -a icml_outputs/logs/exp49_jobids.txt
