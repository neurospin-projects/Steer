#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp10a.sh
# Exp10a: 3 preference schedules (steer / fixed grid / PaLoRA) x 3 seeds at 512/256 with gradient diagnostics:
# 9 train -> 18 probe -> summary. References (Exp08 cond / fixed / off) come from the 20261127 Exp09 re-probe.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127
for n in exp08_cond_s42_best exp08_fixed_U2_s42_best exp08_off_s42_best; do
  [ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/$n" ] || { echo "missing reference probes $n -- nothing submitted"; exit 1; }
done
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp10a_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP10A_DATE=$D,REF_PROBES=$REF_PROBES"
S=steer_v2/jeanzay/exp10a_annealing_gradients.slurm
T=$(sbatch --parsable --job-name=v2_exp10a_train --array=0-8 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp10a_probe --array=0-17 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp10a_summary --time=01:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp10a: train $T (9) -> probe $P (18) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp10a_jobids.txt
