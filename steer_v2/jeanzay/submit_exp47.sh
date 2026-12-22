#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp47.sh
# 18 independent evaluation tasks; no dependencies; re-submitting skips finished outputs.
set -e
cd "$SCRATCH/icml_v2"
N=$(wc -l < steer_v2/exp47_noise_sweep/runs47.txt)
j=$(sbatch --parsable --array=0-$((N - 1)) steer_v2/jeanzay/exp47.slurm)
echo "exp47 array $j (0-$((N - 1)))" | tee -a icml_outputs/logs/exp47_jobids.txt
