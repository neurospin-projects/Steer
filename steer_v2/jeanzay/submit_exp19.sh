#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp19.sh
# Exp19 ORACLE: cross-shape same-U1 positives chosen with labels (A = 0.5, 1.0), fixed U1 / C, 3 seeds: 12 train -> 12 probe -> summary.
# References: Exp08 fixed U1 / C (Exp09 re-probe 20261127) and Exp18 nnpos (probes 20261213).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; EXP18_DATE=20261213
for s in 42 43 44; do for l in U1 C; do
  [ -f "icml_outputs/checkpoints/exp08_fixed_${l}_s$s/best_enc_m1.pth" ] || { echo "missing exp08_fixed_${l}_s$s -- nothing submitted"; exit 1; }
  [ -f "icml_outputs/checkpoints/exp18_fixed_nnpos_a1_${l}_s$s/config.json" ] || { echo "missing exp18_fixed_nnpos_a1_${l}_s$s -- nothing submitted"; exit 1; }
done; [ -f "steer_v2/exp13_u1_hard_negatives/assets/clip_m1_train_s$s.npy" ] || { echo "missing shape embedding s$s -- nothing submitted"; exit 1; }; done
[ -d "icml_outputs/exp18_u1_positives/${EXP18_DATE}_probes" ] || { echo "missing Exp18 probes -- nothing submitted"; exit 1; }
grep -q '"exp19"' steer_v2/lib/paths.py || { echo "code not pushed (no exp19 phase) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp19_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP19_DATE=$D,REF_PROBES=$REF_PROBES,EXP18_DATE=$EXP18_DATE"
S=steer_v2/jeanzay/exp19_u1_oracle.slurm
T=$(sbatch --parsable --job-name=v2_exp19_train --array=0-11 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp19_probe --array=0-11 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp19_summary --time=03:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp19: train $T (12) -> probe $P (12) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp19_jobids.txt
