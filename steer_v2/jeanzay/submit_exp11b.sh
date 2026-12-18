#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp11b.sh
# Exp11b: B_late and B_all trained for 200 epochs with the component-wise early-stopping checkpoint (validation only),
# 6 train -> 18 probe (cwes / best / final) -> summary against the 100-epoch Exp11 runs and final-layer LoRA.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; EXP10A_PROBES=20261211; EXP11_PROBES=20261211
for n in exp11_cond_B_all_s42_final exp11_cond_B_late_s42_best; do
  [ -d "icml_outputs/exp11_adapter_placement/${EXP11_PROBES}_probes/$n" ] || { echo "missing Exp11 probes $n -- nothing submitted"; exit 1; }
done
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp11b_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D="$(date +%Y%m%d)_e200"
E="ALL,EXP11B_DATE=$D,REF_PROBES=$REF_PROBES,EXP10A_PROBES=$EXP10A_PROBES,EXP11_PROBES=$EXP11_PROBES"
S=steer_v2/jeanzay/exp11b_long_cwes.slurm
T=$(sbatch --parsable --job-name=v2_exp11b_train --array=0-5 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp11b_probe --array=0-17 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp11b_summary --time=01:30:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp11b: train $T (6) -> probe $P (18) -> summary $Q   (outputs ${D}_*)"
echo "$T $P $Q $D" > icml_outputs/logs/exp11b_jobids.txt
