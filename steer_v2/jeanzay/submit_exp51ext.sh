#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp51ext.sh      (one job: four configurations, with their evaluations)
set -e
cd "$SCRATCH/icml_v2"
[ -f icml_outputs/checkpoints/exp48_red128_condmine_s42/DONE ] || { echo "Exp48 F checkpoint not found"; exit 1; }
j=$(sbatch --parsable steer_v2/jeanzay/exp51ext.slurm)
echo "exp51ext job $j" | tee -a icml_outputs/logs/exp51_jobids.txt
