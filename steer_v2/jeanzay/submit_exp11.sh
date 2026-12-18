#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp11.sh
# Exp11: adapter placement (B_late, B_all) and strength (D_all, C_all) x 3 seeds, PaLoRA schedule: 12 train -> 24 probe
# -> summary. Arm A (final-layer LoRA, PaLoRA schedule) = the Exp10a palora runs, already trained and probed.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; EXP10A_PROBES=20261211
for s in 42 43 44; do
  [ -d "icml_outputs/exp10a_annealing_gradients/${EXP10A_PROBES}_probes/exp10a_cond_palora_s${s}_best" ] || { echo "missing Exp10a palora probes s$s -- nothing submitted"; exit 1; }
done
[ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/exp08_fixed_U2_s42_best" ] || { echo "missing reference probes -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp11_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP11_DATE=$D,REF_PROBES=$REF_PROBES,EXP10A_PROBES=$EXP10A_PROBES"
S=steer_v2/jeanzay/exp11_adapter_placement.slurm
T=$(sbatch --parsable --job-name=v2_exp11_train --array=0-11 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp11_probe --array=0-23 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp11_summary --time=01:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp11: train $T (12) -> probe $P (24) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp11_jobids.txt
