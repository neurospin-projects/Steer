#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp08.sh
# Preflight, then three chained jobs: train array (27) -> probe array (54) -> summary.
# Probes wait for ALL training tasks (afterany: a failed run is skipped by its probe task, not blocking).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp08_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted (see icml_outputs/logs/preflight_exp08_*.txt)"; exit 1; }
D=$(date +%Y%m%d)
S=steer_v2/jeanzay/exp08_steer_preference.slurm
# EVAL_ONLY=1: checkpoints already trained -> submit probe + summary only (no training)
if [ "${EVAL_ONLY:-0}" = 1 ]; then T=none; DEP=""; else
  T=$(sbatch --parsable --job-name=v2_exp08_train --array=0-26 --time=04:00:00 --export=ALL,MODE=train,EXP08_DATE=$D $S)
  DEP="--dependency=afterany:$T"; fi
P=$(sbatch --parsable --job-name=v2_exp08_probe --array=0-53 --time=04:00:00 $DEP --export=ALL,MODE=probe,EXP08_DATE=$D $S)
Q=$(sbatch --parsable --job-name=v2_exp08_summary --time=01:00:00 --dependency=afterany:$P --export=ALL,MODE=summary,EXP08_DATE=$D $S)
echo "train $T  ->  probe $P  ->  summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp08_jobids.txt
