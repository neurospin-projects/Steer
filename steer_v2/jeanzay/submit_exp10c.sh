#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp10c.sh
# Exp10c LoRA-expressivity test at the U2 vertex (VERTEX=U1|R for the others): 9 fine-tuning runs from the Exp08
# conditional checkpoints (lora / lora_heads / all x seeds 42-44) -> 18 probe tasks -> summary.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; V="${VERTEX:-U2}"
for s in 42 43 44; do
  [ -f "icml_outputs/checkpoints/exp08_cond_s$s/best_enc_m2.pth" ] || { echo "missing exp08_cond_s$s weights -- nothing submitted"; exit 1; }
  [ -f "icml_outputs/checkpoints/exp08_fixed_${V}_s$s/config.json" ] || { echo "missing exp08_fixed_${V}_s$s -- nothing submitted"; exit 1; }
done
[ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/exp08_cond_s42_best" ] || { echo "missing reference probes -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp10c_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D="$(date +%Y%m%d)_$V"
E="ALL,EXP10C_DATE=$D,REF_PROBES=$REF_PROBES,VERTEX=$V"
S=steer_v2/jeanzay/exp10c_lora_expressivity.slurm
T=$(sbatch --parsable --job-name=v2_exp10c_train --array=0-8 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp10c_probe --array=0-17 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp10c_summary --time=00:45:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp10c ($V): train $T (9) -> probe $P (18) -> summary $Q   (outputs ${D}_*)"
echo "$T $P $Q $D" > icml_outputs/logs/exp10c_jobids.txt
