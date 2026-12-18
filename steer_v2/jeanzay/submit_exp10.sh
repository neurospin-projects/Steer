#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp10.sh
# Exp10: stochastic preference training (B) at 512/256, seeds 42-44: 3 train -> 6 probe -> gradient audit + summary.
# Regime A (all preferences averaged) = the existing Exp08 cond checkpoints, already re-probed with the same protocol (20261127).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127
for n in exp08_cond_s42_best exp08_fixed_U1_s42_best exp08_off_s42_best; do
  [ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/$n" ] || { echo "missing reference probes $n -- nothing submitted"; exit 1; }
done
[ -f icml_outputs/checkpoints/exp08_cond_s42/config.json ] || { echo "missing Exp08 checkpoints -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp10_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP10_DATE=$D,REF_PROBES=$REF_PROBES"
S=steer_v2/jeanzay/exp10_conditional_training.slurm
T=$(sbatch --parsable --job-name=v2_exp10_train --array=0-2 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp10_probe --array=0-5 --dependency=afterany:$T --export=$E,MODE=probe $S)
A=$(sbatch --parsable --job-name=v2_exp10_audit --time=00:45:00 --dependency=afterany:$T --export=$E,MODE=audit $S)
Q=$(sbatch --parsable --job-name=v2_exp10_summary --time=00:45:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp10: train $T (3) -> probe $P (6) + audit $A -> summary $Q   (outputs dated $D)"
echo "$T $P $A $Q $D" > icml_outputs/logs/exp10_jobids.txt
