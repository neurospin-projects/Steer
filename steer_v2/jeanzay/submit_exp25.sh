#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp25.sh
# Exp25: gradient routing of the mined U1 term (u1ad_head, u1ad) x 3 seeds: 6 train -> 30 probe -> audit + summary.
# References: Exp24 (A, exp24_cond_d9600full, pair identity 20261213) and Exp14 B (B0, exp14_cond_d9600, pair identity 20261212).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
EXP14_DATE=20261212; EXP24_DATE=20261213
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for s in 42 43 44; do
  [ -f "steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz" ] || { echo "missing mining9600 asset s$s -- nothing submitted"; exit 1; }
  [ -f "icml_outputs/checkpoints/exp24_cond_d9600full_s$s/cwes_enc_m1.pth" ] || { echo "missing Exp24 checkpoint s$s -- nothing submitted"; exit 1; }
  [ -f "icml_outputs/checkpoints/exp14_cond_d9600_s$s/cwes_enc_m1.pth" ] || { echo "missing Exp14 B checkpoint s$s -- nothing submitted"; exit 1; }
done
grep -q 'ROUTES = ' steer_v2/exp08_steer_preference/train.py || { echo "code not pushed (no exp25 routing) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp25_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP25_DATE=$D,EXP14_DATE=$EXP14_DATE,EXP24_DATE=$EXP24_DATE"
S=steer_v2/jeanzay/exp25_routing.slurm
T=$(sbatch --parsable --job-name=v2_exp25_train --array=0-5 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp25_probe --array=0-29 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp25_summary --time=08:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp25: train $T (6) -> probe $P (30) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp25_jobids.txt
