#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50mb.sh      (4 jobs: UR-FUNNY A, B; MOSEI multitask A, B). Node jzxh026 is left out: a job froze there on 2026-12-23.
set -e
cd "$SCRATCH/icml_v2"; bash steer_v2/jeanzay/mb_catalog_jz.sh > /dev/null
J=steer_v2/jeanzay/steer_exp50mb.slurm
h=$(sbatch --parsable --exclude=jzxh026 --array=0-1 --time=04:30:00 $J); m=$(sbatch --parsable --exclude=jzxh026 --array=2-3 --time=15:00:00 $J)
echo "steer_exp50mb UR-FUNNY $h, MOSEI multitask $m" | tee -a icml_outputs/logs/s50mb_jobids.txt
