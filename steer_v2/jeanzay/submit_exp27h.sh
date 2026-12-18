#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp27h.sh
# Exp27h: D recipe with 64-d heads and / or 5 preferences per step: H, Hp5, Dp5 x 3 seeds: 9 train -> 36 probe -> summary.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
EXP27_DATE=20261214
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for s in 42 43 44; do
  [ -f "steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz" ] || { echo "missing mining9600 asset s$s -- nothing submitted"; exit 1; }
  [ -f "icml_outputs/checkpoints/exp27_cond_d9600unifullexcl_s$s/cwes_enc_m1.pth" ] || { echo "missing reference D s$s -- nothing submitted"; exit 1; }
done
[ -d "icml_outputs/exp27_exclusive_routing/${EXP27_DATE}_probes/exp27_cond_d9600unifullexcl_s42_cwes" ] || { echo "missing D reference probes -- nothing submitted"; exit 1; }
grep -q '"exp25", "exp27") and 1 <= a.prefs_per_step' steer_v2/exp08_steer_preference/train.py || { echo "code not pushed (no exp27 --prefs-per-step) -- nothing submitted"; exit 1; }
grep -q 'def decide_27h' steer_v2/exp14_datascale/analyze_datascale.py || { echo "code not pushed (no exp27h analysis) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp27h_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
[ "$D" = "$EXP27_DATE" ] && { echo "same date as the D reference outputs -- submit tomorrow or change H_DATE"; exit 1; }
E="ALL,H_DATE=$D,EXP27_DATE=$EXP27_DATE"
S=steer_v2/jeanzay/exp27h_heads64_p5.slurm
T=$(sbatch --parsable --job-name=v2_exp27h_train --array=0-8 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp27h_probe --array=0-35 --time=03:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp27h_summary --time=12:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp27h: train $T (9) -> probe $P (36) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D" > icml_outputs/logs/exp27h_jobids.txt
