#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp14b.sh
# Exp14b: 9,600 pairs at 2x (4,800 / epoch) and 4x (9,600 / epoch) updates, 3 seeds each: 6 train -> 48 probe -> pair identity + summary.
# References: Exp14 A / B checkpoints and their probes (EXP14_DATE).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
EXP14_DATE=${EXP14_DATE:-20261212}
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] && [ "$(ls $XD/M1_shape_R_U1 | wc -l)" = 7200 ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
[ -d "icml_outputs/exp14_datascale/${EXP14_DATE}_probes/exp14_cond_d9600_s42_cwes" ] || { echo "missing Exp14 reference probes ($EXP14_DATE) -- nothing submitted"; exit 1; }
grep -q 'FAM_14B' steer_v2/exp14_datascale/analyze_datascale.py || { echo "code not pushed (no exp14b analysis) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp14b_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP14_DATE=$EXP14_DATE,EXP14B_DATE=$D"
S=steer_v2/jeanzay/exp14b_updates.slurm
T2=$(sbatch --parsable --job-name=v2_exp14b_train --array=0-2 --time=05:00:00 --export=$E,MODE=train $S)
T4=$(sbatch --parsable --job-name=v2_exp14b_train --array=3-5 --time=10:00:00 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp14b_probe --array=0-47 --time=03:00:00 --dependency=afterany:$T2:$T4 --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp14b_summary --time=04:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp14b: train $T2 (2x, 3) + $T4 (4x, 3) -> probe $P (48) -> summary $Q   (outputs dated $D)"
echo "$T2 $T4 $P $Q $D" > icml_outputs/logs/exp14b_jobids.txt
