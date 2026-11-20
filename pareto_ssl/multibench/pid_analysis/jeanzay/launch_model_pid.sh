#!/bin/bash
# Submit model-PID jobs for PRISM checkpoints on the real benchmarks (Jean-Zay).
#
# Run from the login node inside $SCRATCH/pareto_ssl_multibench.
#
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_model_pid.sh                     # mosei, lc0, 5 seeds
#   DATASETS="mosei avmnist" bash .../launch_model_pid.sh
#   DATASETS=avmnist LC=lc05 bash .../launch_model_pid.sh
#   DATASETS=chsims TASKS="M T V" LC=lc05 PROBE_FIT=train bash .../launch_model_pid.sh
#   DRY=1 bash .../launch_model_pid.sh                                                      # print, don't submit
#
# lam_club and probe-fit must match whatever the results table for that dataset reports,
# otherwise the PID curve describes a different model than the accuracy column next to it.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="${CODE_ROOT:-$SCRATCH/pareto_ssl_multibench}"
# Checkpoints live under $SCRATCH/Output on Jean-Zay. The longer
# pareto_ssl/multibench/results/Output/... path is the LOCAL layout, created by
# pull_outputs.sh when it copies $SCRATCH/Output/ into the repo -- using it here finds
# nothing and the launcher just prints "missing ... skipped".
MB_OUT="${MB_OUT:-$SCRATCH/Output/multibench}"
OUTROOT="${OUTROOT:-$SCRATCH/Output/model_pid}"

DATASETS=${DATASETS:-"mosei"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
LC=${LC:-lc0}
PROBE_FIT=${PROBE_FIT:-valid}
TASKS=${TASKS:-}
MAX_N=${MAX_N:-2000}
DISCRIM_EPOCHS=${DISCRIM_EPOCHS:-40}
NULL_PERMS=${NULL_PERMS:-0}
TIME=${TIME:-04:00:00}
DRY=${DRY:-0}

mkdir -p "$OUTROOT"
n=0
for ds in $DATASETS; do
  for s in $SEEDS; do
    enc="$MB_OUT/$ds/approach5/simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_${LC}_base_seed${s}"
    if [ ! -f "$enc/train_meta.json" ]; then echo "  missing $enc -- skipped"; continue; fi
    for t in ${TASKS:-__none__}; do
      tag="${ds}_${LC}_s${s}"; task_arg=""
      if [ "$t" != "__none__" ]; then tag="${tag}_${t}"; task_arg="--task $t"; fi
      [ "$PROBE_FIT" != "valid" ] && tag="${tag}_pf${PROBE_FIT}"
      out="$OUTROOT/model_pid_${tag}.json"
      if [ -s "$out" ]; then echo "  have $out -- skipped"; continue; fi
      slurm=$(mktemp /tmp/model_pid_XXXX.slurm)
      sed -e "s|XX_JOBNAME|mpid_${tag}|g" -e "s|XX_TIME|$TIME|g" \
          -e "s|XX_ENC_DIR|$enc|g" -e "s|XX_DATASET|$ds|g" -e "s|XX_OUT|$out|g" \
          -e "s|XX_PROBE_FIT|$PROBE_FIT|g" -e "s|XX_MAX_N|$MAX_N|g" \
          -e "s|XX_DISCRIM_EPOCHS|$DISCRIM_EPOCHS|g" -e "s|XX_NULL_PERMS|$NULL_PERMS|g" \
          -e "s|XX_TASK_ARG|$task_arg|g" "$HERE/model_pid.slurm" > "$slurm"
      if [ "$DRY" = "1" ]; then echo "  would submit mpid_${tag}  ($enc)"; else sbatch "$slurm"; fi
      rm -f "$slurm"; n=$((n+1))
    done
  done
done
echo "$n job(s); results -> $OUTROOT"
