#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp14.sh
# Exp14: B_all at 2,400 vs 9,600 training pairs (equal updates), 3 seeds: 6 train -> 48 probe -> pair-identity + summary.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] && [ "$(ls $XD/M1_shape_R_U1 | wc -l)" = 7200 ] || { echo "extra training pairs missing (push first) -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp14_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP14_DATE=$D"
S=steer_v2/jeanzay/exp14_datascale.slurm
T=$(sbatch --parsable --job-name=v2_exp14_train --array=0-5 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp14_probe --array=0-47 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp14_summary --time=04:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp14: train $T (6) -> probe $P (48) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp14_jobids.txt
