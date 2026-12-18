#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp29.sh
# Exp29 Priority 1: 42 training runs (A1, A3, C1 x 3; 7 adapter + 4 plain specialists x 3) -> 48 diagnostics + pair identity.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for s in 42 43 44; do
  [ -f "steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz" ] || { echo "missing mining9600 asset s$s -- nothing submitted"; exit 1; }
  for n in exp27_cond_d9600unifull exp27_cond_d9600unifullexcl; do
    [ -f "icml_outputs/checkpoints/${n}_s$s/cwes_enc_m1.pth" ] || { echo "missing reference ${n}_s$s -- nothing submitted"; exit 1; }
  done
done
grep -q 'CLUB_OFF = False' steer_v2/exp08_steer_preference/train.py && grep -q 'def decide_pair' steer_v2/exp29_steer_v2_ablations/analyze_exp29.py \
  || { echo "code not pushed (no exp29) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp29_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
S=steer_v2/jeanzay/exp29_ablations.slurm
T=$(sbatch --parsable --job-name=v2_exp29_train --array=0-41 --export=ALL,MODE=train,EXP29_DATE=$D $S)
G=$(sbatch --parsable --job-name=v2_exp29_diag --array=0-47 --time=04:00:00 --dependency=afterany:$T --export=ALL,MODE=diag,EXP29_DATE=$D $S)
P=$(sbatch --parsable --job-name=v2_exp29_pairs --time=06:00:00 --dependency=afterany:$T --export=ALL,MODE=pairs,EXP29_DATE=$D $S)
echo "exp29: train $T (42) -> diagnostics $G (48), pair identity $P   (outputs dated $D)"
echo "$T $G $P $D" > icml_outputs/logs/exp29_jobids.txt
