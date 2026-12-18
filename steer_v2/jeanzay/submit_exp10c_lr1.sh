#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp10c_lr1.sh
# Exp10c rerun (declared change): adapter learning rate x1 instead of x10 for `lora` and `lora_heads` at U2,
# 6 fine-tuning runs -> 12 probe tasks -> summary that also reads the first run (all control, lr x10 arms).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; PREV_PROBES=20261211_U2; V=U2
[ -d "icml_outputs/exp10c_lora_expressivity/${PREV_PROBES}_probes/exp10c_U2_all_s42_best" ] || { echo "missing the first Exp10c probes -- nothing submitted"; exit 1; }
for s in 42 43 44; do
  [ -f "icml_outputs/checkpoints/exp08_cond_s$s/best_enc_m2.pth" ] || { echo "missing exp08_cond_s$s weights -- nothing submitted"; exit 1; }
done
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp10c_lr1_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D="$(date +%Y%m%d)_${V}_lr1"
E="ALL,EXP10C_DATE=$D,REF_PROBES=$REF_PROBES,PREV_PROBES=$PREV_PROBES,VERTEX=$V,LR_MULT=1"
S=steer_v2/jeanzay/exp10c_lora_expressivity.slurm
T=$(sbatch --parsable --job-name=v2_exp10c_lr1_train --array=0-5 --export="$E,MODE=train,TRAINS=lora lora_heads" $S)
P=$(sbatch --parsable --job-name=v2_exp10c_lr1_probe --array=0-11 --dependency=afterany:$T --export="$E,MODE=probe,TRAINS=lora lora_heads" $S)
Q=$(sbatch --parsable --job-name=v2_exp10c_lr1_summary --time=00:45:00 --dependency=afterany:$P \
      --export="$E,MODE=summary,VARIANTS=lora lora_heads all lora_lr1 lora_heads_lr1,PRIMARY=lora_lr1" $S)
echo "exp10c lr x1 rerun: train $T (6) -> probe $P (12) -> summary $Q   (outputs ${D}_*)"
echo "$T $P $Q $D" > icml_outputs/logs/exp10c_lr1_jobids.txt
