#!/bin/bash
# PID of the fixed-representation baselines: one point per method.
#
# Step 1 (dumps, separate jobs — run these first and let them finish):
#   cd $SCRATCH/pareto_ssl_multibench && for spec in gmc:_fo64 comm:_fo64 \
#     factorcl:_pd7_official clip:_pd32; do m=${spec%%:*}; rt=${spec##*:}; \
#     SAVE_Z_DIR=$SCRATCH/Output/pid_z bash pareto_ssl/multibench/jeanzay/launch_probe_baselines.sh \
#     --dataset mosei --method $m --seed 42 --run_tag $rt; done
#
# Step 2 (this script):
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_baseline_pid.sh
#   DATASET=mosei SEED=42 DRY=1 bash .../launch_baseline_pid.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZDIR=${ZDIR:-$SCRATCH/Output/pid_z}
OUTROOT=${OUTROOT:-$SCRATCH/Output/baseline_pid}
DATASET=${DATASET:-mosei}
SEED=${SEED:-42}
# method:run_tag — the run tag must match the TRAINING dir, i.e. the width-matched runs
METHODS=${METHODS:-"gmc:_fo64 comm:_fo64 factorcl:_pd7_official clip:_pd32"}
MAX_N=${MAX_N:-2000}
DISCRIM_EPOCHS=${DISCRIM_EPOCHS:-40}
NULL_PERMS=${NULL_PERMS:-0}
TIME=${TIME:-02:00:00}
DRY=${DRY:-0}

mkdir -p "$OUTROOT"
n=0
for spec in $METHODS; do
    m=${spec%%:*}; rt=${spec##*:}
    z="$ZDIR/${m}_filmnone${rt}_base_matched_seed${SEED}.npz"
    if [ ! -s "$z" ]; then echo "  missing dump $z -- run step 1 first"; continue; fi
    out="$OUTROOT/${DATASET}_${m}_s${SEED}.json"
    if [ -s "$out" ]; then echo "  have $out -- skipped"; continue; fi
    slurm=$(mktemp /tmp/bpid_XXXX.slurm)
    sed -e "s|XX_JOBNAME|bpid_${DATASET}_${m}_s${SEED}|g" -e "s|XX_TIME|$TIME|g" \
        -e "s|XX_Z|$z|g" -e "s|XX_DATASET|$DATASET|g" -e "s|XX_METHOD|$m|g" \
        -e "s|XX_OUT|$out|g" -e "s|XX_MAX_N|$MAX_N|g" \
        -e "s|XX_DISCRIM_EPOCHS|$DISCRIM_EPOCHS|g" -e "s|XX_NULL_PERMS|$NULL_PERMS|g" \
        "$HERE/baseline_pid.slurm" > "$slurm"
    if [ "$DRY" = "1" ]; then echo "  would submit bpid_${DATASET}_${m}_s${SEED}  ($z)"; else sbatch "$slurm"; fi
    rm -f "$slurm"; n=$((n+1))
done
echo "$n job(s); results -> $OUTROOT"
