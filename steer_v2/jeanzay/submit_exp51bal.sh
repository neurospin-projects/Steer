#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp51bal.sh      (one job: kernel diagnostic, then the two balanced configurations, with their evaluations)
set -e
cd "$SCRATCH/icml_v2"
for c in exp48_red128_condmine_s42 exp51_full_linear5_s42 exp51_kern_control_s42 exp51_kern_linear5_s42 exp51_kern_kernel5_s42; do [ -f "icml_outputs/checkpoints/$c/DONE" ] || { echo "checkpoint $c not found"; exit 1; }; done
j=$(sbatch --parsable steer_v2/jeanzay/exp51bal.slurm)
echo "exp51bal job $j" | tee -a icml_outputs/logs/exp51_jobids.txt
