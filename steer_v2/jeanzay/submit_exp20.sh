#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp20.sh
# Exp20: U1 CLUB weight X = 0 / 1 / 1.5 (X = 0.5 = existing references): 18 fixed + 9 conditional runs -> 36 probes -> summary.
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
XD=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
[ -f "$XD/metadata_train_extra.json" ] || { echo "extra training pairs missing -- nothing submitted"; exit 1; }
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for s in 42 43 44; do
  for n in exp08_fixed_U1_s$s exp08_fixed_C_s$s; do [ -f "icml_outputs/checkpoints/$n/best_enc_m1.pth" ] || { echo "missing $n -- nothing submitted"; exit 1; }; done
  [ -f "icml_outputs/checkpoints/exp14_cond_d9600_s$s/cwes_enc_m1.pth" ] || { echo "missing exp14_cond_d9600_s$s cwes -- nothing submitted"; exit 1; }
done
grep -q '"exp20"' steer_v2/lib/paths.py || { echo "code not pushed (no exp20 phase) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp20_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
E="ALL,EXP20_DATE=$D"
S=steer_v2/jeanzay/exp20_club_strength.slurm
TF=$(sbatch --parsable --job-name=v2_exp20_train --array=0-17 --time=03:00:00 --export=$E,MODE=train $S)
TC=$(sbatch --parsable --job-name=v2_exp20_train --array=18-26 --time=05:00:00 --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp20_probe --array=0-35 --time=03:00:00 --dependency=afterany:$TF:$TC --export=$E,MODE=probe $S)
Q=$(sbatch --parsable --job-name=v2_exp20_summary --time=01:00:00 --dependency=afterany:$P --export=$E,MODE=summary $S)
echo "exp20: train $TF (18 fixed) + $TC (9 cond) -> probe $P (36) -> summary $Q   (outputs dated $D)"
echo "$TF $TC $P $Q $D" > icml_outputs/logs/exp20_jobids.txt
