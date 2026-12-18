#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp13.sh
# Exp13: fixed U1 and fixed C trained with the shape-weighted U1 NT-Xent (3 seeds): 6 train -> 12 probe -> diagnosis + summary.
# The original-loss models are the Exp08 fixed U1 / C checkpoints (Exp09 re-probe 20261127).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127
for s in 42 43 44; do
  [ -f "steer_v2/exp13_u1_hard_negatives/assets/clip_m1_train_s$s.npy" ] || { echo "missing shape embedding s$s (push first) -- nothing submitted"; exit 1; }
  [ -f "icml_outputs/checkpoints/exp08_fixed_U1_s$s/best_enc_m1.pth" ] || { echo "missing exp08_fixed_U1_s$s -- nothing submitted"; exit 1; }
done
[ -d "icml_outputs/exp09_training_capacity/${REF_PROBES}_probes/exp08_fixed_U1_s42_best" ] || { echo "missing reference probes -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp13_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP13_DATE=$D,REF_PROBES=$REF_PROBES"
S=steer_v2/jeanzay/exp13_u1_hard_negatives.slurm
T=$(sbatch --parsable --job-name=v2_exp13_train --array=0-5 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp13_probe --array=0-11 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp13_summary --time=01:30:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp13: train $T (6) -> probe $P (12) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp13_jobids.txt
