#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp27.sh
# Exp27: B (exclusive, no mining), C (unified mining, unrestricted), D (unified mining, exclusive) x 3 seeds: 9 train -> 36 probe -> summary.
# Reused: A = exp14_cond_d9600, C = exp24_cond_d9600full, Rh = exp25 route u1ad_head (probes 20261214, Exp25 protocol).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
EXP14_DATE=20261212; EXP24_DATE=20261213; EXP25_DATE=20261214
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for s in 42 43 44; do
  [ -f "steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz" ] || { echo "missing mining9600 asset s$s -- nothing submitted"; exit 1; }
  for n in exp14_cond_d9600 exp24_cond_d9600full exp25_cond_d9600route_u1ad_head; do
    [ -f "icml_outputs/checkpoints/${n}_s$s/cwes_enc_m1.pth" ] || { echo "missing ${n}_s$s -- nothing submitted"; exit 1; }
  done
done
[ -d "icml_outputs/exp25_gradient_routing/${EXP25_DATE}_probes/exp24_cond_d9600full_s42_cwes" ] || { echo "missing Exp25-protocol reference probes -- nothing submitted"; exit 1; }
grep -q 'exclusive=a.routing == "exclusive"' steer_v2/exp08_steer_preference/train.py || { echo "code not pushed (no exp27) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp27_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP27_DATE=$D,EXP14_DATE=$EXP14_DATE,EXP24_DATE=$EXP24_DATE,EXP25_DATE=$EXP25_DATE"
S=steer_v2/jeanzay/exp27_exclusive_routing.slurm
T=$(sbatch --parsable --job-name=v2_exp27_train --array=0-8 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp27_probe --array=0-35 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp27_summary --time=12:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp27: train $T (9) -> probe $P (36) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp27_jobids.txt
