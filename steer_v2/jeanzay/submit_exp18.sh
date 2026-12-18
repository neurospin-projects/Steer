#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp18.sh
# Exp18: softer shape weighting (T = 0.3, 1.0) and cross-shape nearest-neighbour positives (A = 0.5, 1.0) for the U1 objective,
# fixed U1 and fixed C, 3 seeds: 24 train -> 24 probe -> diagnosis + summary. References: Exp08 fixed U1 / C (Exp09 re-probe
# 20261127) and Exp13 shape-weighted T = 0.1 (probes 20261212).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; EXP13_DATE=20261212
for s in 42 43 44; do
  [ -f "steer_v2/exp13_u1_hard_negatives/assets/clip_m1_train_s$s.npy" ] || { echo "missing shape embedding s$s -- nothing submitted"; exit 1; }
  for l in U1 C; do
    [ -f "icml_outputs/checkpoints/exp08_fixed_${l}_s$s/best_enc_m1.pth" ] || { echo "missing exp08_fixed_${l}_s$s -- nothing submitted"; exit 1; }
    [ -f "icml_outputs/checkpoints/exp13_fixed_shapeneg_${l}_s$s/config.json" ] || { echo "missing exp13_fixed_shapeneg_${l}_s$s -- nothing submitted"; exit 1; }
  done
done
[ -d "icml_outputs/exp13_u1_hard_negatives/${EXP13_DATE}_probes" ] || { echo "missing Exp13 probes -- nothing submitted"; exit 1; }
grep -q '"exp18"' steer_v2/lib/paths.py || { echo "code not pushed (no exp18 phase) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp18_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP18_DATE=$D,REF_PROBES=$REF_PROBES,EXP13_DATE=$EXP13_DATE"
S=steer_v2/jeanzay/exp18_u1_positives.slurm
T=$(sbatch --parsable --job-name=v2_exp18_train --array=0-23 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp18_probe --array=0-23 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp18_summary --time=02:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp18: train $T (24) -> probe $P (24) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp18_jobids.txt
