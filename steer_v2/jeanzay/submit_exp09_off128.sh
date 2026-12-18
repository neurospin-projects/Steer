#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp09_off128.sh
#   CAND=512x64h128 (encoder 512, heads 512->128->64) runs the second prespecified candidate; default 128x64.
# Exp09 follow-up, prespecified capacity check: preference-independent STEER at 128/64, seeds 42-44
# (3 training runs -> 6 probe tasks -> summary). 512/256 and 64/32 come from the existing 20261127 Exp09 probes.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127
CAND="${CAND:-128x64}"; TAG=$([ "$CAND" = 128x64 ] && echo off128 || echo "off$CAND")
[ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/exp09_d64x32_off_s42_best" ] \
  && [ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/exp08_off_s42_best" ] \
  || { echo "missing the ${REF_PROBES} Exp09 reference probes -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp09_${TAG}_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D="$(date +%Y%m%d)_$TAG"
E="ALL,SIZES=$CAND,ARMS=off,REFS=none,EXP09_DATE=$D,REF_PROBES=$REF_PROBES"
S=steer_v2/jeanzay/exp09_training_capacity.slurm
T=$(sbatch --parsable --job-name=v2_exp09_${TAG}_train --array=0-2 --time=02:00:00 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp09_${TAG}_probe --array=0-5 --time=02:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp09_${TAG}_summary --time=00:30:00 --dependency=afterany:$P --export=$E,MODE=summary_off $S)
echo "$CAND off: train $T (3) -> probe $P (6) -> summary $Q   (outputs ${D}_probes, ${D}_summary)"
echo "$T $P $Q $D" > "icml_outputs/logs/exp09_${TAG}_jobids.txt"
