#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp22.sh
# Exp22: label-free mined U1 positives (5 partner rules incl. the matched-precision oracle) x fixed U1 / C x 3 seeds:
# 30 train -> 30 probe -> diagnosis + tables + information analysis. References: Exp08 fixed U1 / C (Exp09 re-probe 20261127),
# Exp19 perfect oracle (A = 1, probes 20261213).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; EXP19_DATE=20261213
for s in 42 43 44; do
  [ -f "steer_v2/exp22_mined_positives/assets/mining_s$s.npz" ] || { echo "missing mining asset s$s (push first) -- nothing submitted"; exit 1; }
  [ -f "steer_v2/exp13_u1_hard_negatives/assets/clip_m1_train_s$s.npy" ] || { echo "missing shape embedding s$s -- nothing submitted"; exit 1; }
  for l in U1 C; do
    [ -f "icml_outputs/checkpoints/exp08_fixed_${l}_s$s/best_enc_m1.pth" ] || { echo "missing exp08_fixed_${l}_s$s -- nothing submitted"; exit 1; }
    [ -f "icml_outputs/checkpoints/exp19_fixed_oracle_a1_${l}_s$s/best_enc_m1.pth" ] || { echo "missing exp19_fixed_oracle_a1_${l}_s$s -- nothing submitted"; exit 1; }
  done
done
[ -d "icml_outputs/exp19_u1_oracle_positives/${EXP19_DATE}_probes" ] || { echo "missing Exp19 probes -- nothing submitted"; exit 1; }
grep -q '"exp22"' steer_v2/lib/paths.py || { echo "code not pushed (no exp22 phase) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp22_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP22_DATE=$D,REF_PROBES=$REF_PROBES,EXP19_DATE=$EXP19_DATE"
S=steer_v2/jeanzay/exp22_mined_positives.slurm
T=$(sbatch --parsable --job-name=v2_exp22_train --array=0-29 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp22_probe --array=0-29 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp22_summary --time=08:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp22: train $T (30) -> probe $P (30) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp22_jobids.txt
