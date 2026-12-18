#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp25p5.sh
# Exp25 with 5 preferences per step: B0p5 / Ap5 / Rhp5 / Rap5 x 3 seeds: 12 train -> 48 probe -> audit + summary.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for s in 42 43 44; do [ -f "steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz" ] || { echo "missing mining9600 asset s$s -- nothing submitted"; exit 1; }; done
grep -q 'prefs-per-step' steer_v2/exp08_steer_preference/train.py || { echo "code not pushed (no --prefs-per-step) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp25p5_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP25P5_DATE=$D"
S=steer_v2/jeanzay/exp25p5_routing.slurm
T=$(sbatch --parsable --job-name=v2_exp25p5_train --array=0-11 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp25p5_probe --array=0-47 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp25p5_summary --time=08:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp25p5: train $T (12) -> probe $P (48) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp25p5_jobids.txt
