#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp24.sh
# Exp24: conditional B_all + full-set mined U1 positives, 3 seeds: 3 train -> 12 probe -> pair identity + summary vs Exp14 B.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
EXP14_DATE=20261212
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for s in 42 43 44; do
  [ -f "steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz" ] || { echo "missing mining9600 asset s$s (push first) -- nothing submitted"; exit 1; }
  [ -d "icml_outputs/exp14_datascale/${EXP14_DATE}_probes/exp14_cond_d9600_s${s}_cwes" ] || { echo "missing Exp14 B reference probes s$s -- nothing submitted"; exit 1; }
done
grep -q '"exp24"' steer_v2/exp08_steer_preference/train.py || { echo "code not pushed (no exp24) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp24_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP24_DATE=$D,EXP14_DATE=$EXP14_DATE"
S=steer_v2/jeanzay/exp24_cond_mined.slurm
T=$(sbatch --parsable --job-name=v2_exp24_train --array=0-2 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp24_probe --array=0-11 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp24_summary --time=03:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp24: train $T (3) -> probe $P (12) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp24_jobids.txt
