#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp47b.sh
# Exp47 Step B: 12 independent tasks (training + own evaluation); re-submitting skips finished parts. Step C is not submitted here.
set -e
cd "$SCRATCH/icml_v2"
test -f steer_v2/exp47b_bottleneck/assets/balanced9600_s42.npz || { echo "mining assets missing: run push_exp08.sh first"; exit 1; }
j=$(sbatch --parsable --array=0-11 steer_v2/jeanzay/exp47b.slurm)
echo "exp47b array $j (0-11)" | tee -a icml_outputs/logs/exp47b_jobids.txt
