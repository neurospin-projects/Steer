#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp43ck.sh
# 57 independent evaluation tasks (~10 min evalfast + mon42 each, limit 40 min); no dependencies; re-submitting skips finished outputs.
set -e
cd "$SCRATCH/icml_v2"
N=$(wc -l < steer_v2/exp43_disentangle/ckscan_runs.txt)
j=$(sbatch --parsable --array=0-$((N - 1)) steer_v2/jeanzay/exp43ck.slurm)
echo "exp43ck array $j (0-$((N - 1)))" | tee -a icml_outputs/logs/exp43ck_jobids.txt
