#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp09.sh
# Pilot by default (SIZES=64x32): 18 training runs -> 72 probe tasks (incl. the Exp08 512/256 reference) -> summary.
# Comparison sizes only if the pilot justifies them: SIZES="32x16 128x64" bash steer_v2/jeanzay/submit_exp09.sh
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
bash steer_v2/jeanzay/preflight_exp08.sh | tee "icml_outputs/logs/preflight_exp09_$(date +%Y%m%d_%H%M%S).txt" | tail -1 | grep -q "PREFLIGHT PASSED" \
  || { echo "preflight failed -- nothing submitted"; exit 1; }
for n in exp08_cond_s42 exp08_off_s42 exp08_fixed_R_s42; do
  [ -f "icml_outputs/checkpoints/$n/best_enc_m1.pth" ] || { echo "missing Exp08 reference weights: $n -- nothing submitted"; exit 1; }
done
SIZES="${SIZES:-64x32}"; NZ=$(echo $SIZES | wc -w)
NT=$((18 * NZ)); NP=$((2 * (NT + 18)))
D=$(date +%Y%m%d)
S=steer_v2/jeanzay/exp09_training_capacity.slurm
T=$(sbatch --parsable --job-name=v2_exp09_train --array=0-$((NT - 1)) --time=04:00:00 --export=ALL,MODE=train,SIZES="$SIZES",EXP09_DATE=$D $S)
P=$(sbatch --parsable --job-name=v2_exp09_probe --array=0-$((NP - 1)) --time=04:00:00 --dependency=afterany:$T --export=ALL,MODE=probe,SIZES="$SIZES",EXP09_DATE=$D $S)
Q=$(sbatch --parsable --job-name=v2_exp09_summary --time=01:00:00 --dependency=afterany:$P --export=ALL,MODE=summary,SIZES="$SIZES",EXP09_DATE=$D $S)
echo "sizes [$SIZES]: train $T ($NT) -> probe $P ($NP) -> summary $Q   (outputs dated $D)"
echo "$T $P $Q $D $SIZES" > icml_outputs/logs/exp09_jobids.txt
