#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp11c.sh
# Exp11c: fixed U2 and preference-off trained for 200 epochs with the component-wise early-stopping checkpoint
# (3 seeds each): 6 train -> 12 probe -> summary against the Exp11b B_late / B_all e200 models.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; EXP11B_PROBES=20261211_e200
[ -d "icml_outputs/exp11_adapter_placement/${EXP11B_PROBES}_probes/exp11_cond_B_all_e200_s42_cwes" ] || { echo "missing Exp11b probes -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp11c_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D="$(date +%Y%m%d)_refs200"
E="ALL,EXP11C_DATE=$D,REF_PROBES=$REF_PROBES,EXP11B_PROBES=$EXP11B_PROBES"
S=steer_v2/jeanzay/exp11c_matched_refs.slurm
T=$(sbatch --parsable --job-name=v2_exp11c_train --array=0-5 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp11c_probe --array=0-11 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp11c_summary --time=00:45:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp11c: train $T (6) -> probe $P (12) -> summary $Q   (outputs ${D}_*)"
echo "$T $P $Q $D" > icml_outputs/logs/exp11c_jobids.txt
