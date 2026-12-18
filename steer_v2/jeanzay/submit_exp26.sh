#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp26.sh
# Exp26: 3 single-U1-objective forms x fixed U1 / C x 3 seeds: 18 train -> 18 probe -> audit + summary.
# References: Exp22 `full` (current two-term form; probes 20261213), Exp08 fixed U1 / C (Exp09 re-probe 20261127), Exp19 oracle (20261213).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
REF_PROBES=20261127; EXP22_DATE=20261213; EXP19_DATE=20261213
for s in 42 43 44; do
  [ -f "steer_v2/exp22_mined_positives/assets/mining_s$s.npz" ] || { echo "missing mining asset s$s -- nothing submitted"; exit 1; }
  for l in U1 C; do [ -f "icml_outputs/checkpoints/exp22_fixed_full_${l}_s$s/best_enc_m1.pth" ] || { echo "missing exp22_fixed_full_${l}_s$s -- nothing submitted"; exit 1; }; done
done
[ -d "icml_outputs/exp22_mined_positives/${EXP22_DATE}_probes" ] || { echo "missing Exp22 probes -- nothing submitted"; exit 1; }
grep -q 'def unified_u1' steer_v2/exp08_steer_preference/train.py || { echo "code not pushed (no exp26) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp26_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP26_DATE=$D,REF_PROBES=$REF_PROBES,EXP22_DATE=$EXP22_DATE,EXP19_DATE=$EXP19_DATE"
S=steer_v2/jeanzay/exp26_unified_u1.slurm
T=$(sbatch --parsable --job-name=v2_exp26_train --array=0-17 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp26_probe --array=0-17 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp26_summary --time=08:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp26: train $T (18) -> probe $P (18) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp26_jobids.txt
