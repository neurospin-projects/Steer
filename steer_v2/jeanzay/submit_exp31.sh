#!/bin/bash
# Run ON JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp31.sh          (smoke -> train -> probe)
#   SKIP_SMOKE=1 bash steer_v2/jeanzay/submit_exp31.sh   only after a successful smoke run
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
[ -f v1_snapshot/pareto_ssl/multibench/benchmark_multibench.py ] || { echo "V1 MultiBench code missing in v1_snapshot (push first) -- nothing submitted"; exit 1; }
bash steer_v2/jeanzay/mb_catalog_jz.sh > /dev/null || { echo "MultiBench data missing -- nothing submitted (run check_exp30_31.sh)"; exit 1; }
grep -q 'def step_accumulate' steer_v2/exp31_real_world/train_mb_v2.py || { echo "code not pushed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d); E="ALL,EXP31_DATE=$D"; S=steer_v2/jeanzay/exp31_real_world.slurm
if [ -z "$SKIP_SMOKE" ]; then
  SM=$(sbatch --parsable --job-name=v2_exp31_smoke --array=0-3 --time=01:00:00 --export=$E,MODE=smoke $S); DEP="--dependency=afterok:$SM"
else SM=none; DEP=""; fi
T=$(sbatch --parsable --job-name=v2_exp31_train --array=0-47 $DEP --export=$E,MODE=train $S)
P=$(sbatch --parsable --job-name=v2_exp31_probe --array=0-47 --time=06:00:00 --dependency=afterany:$T --export=$E,MODE=probe $S)
echo "exp31: smoke $SM (4) -> train $T (48, only if every smoke task succeeds) -> probe $P (48)   (dated $D)"
echo "$SM $T $P $D" > icml_outputs/logs/exp31_jobids.txt
