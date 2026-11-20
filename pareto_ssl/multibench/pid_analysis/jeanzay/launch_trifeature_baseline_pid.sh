#!/bin/bash
# Trifeature baseline PID on Jean-Zay: one job per (method, seed).
#
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_trifeature_baseline_pid.sh
#   SEEDS="42 43 44 45 46" bash .../launch_trifeature_baseline_pid.sh
#   METHODS="gmc:gmc comm:comm" DRY=1 bash .../launch_trifeature_baseline_pid.sh
#
# METHODS entries are <probe method>:<checkpoint subdir>. `factorcl:factorcl_heads` reads
# the factorcl_heads checkpoint but probes the SINGLE concatenated vector
# (inference_mode factorcl_concat) -- the fair fixed-representation comparison. Add
# factorcl_heads:factorcl_heads for the task-oracle read-out, which the output flags.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="${CODE_ROOT:-$SCRATCH/pareto_ssl_multibench}"
PARTS="${PARTS:-$CODE_ROOT/pareto_ssl/results_corr_sweep/_parts}"
DATA_DIR="${DATA_DIR:-$CODE_ROOT/CoMM/data/tri15_corr00}"
OUTROOT="${OUTROOT:-$SCRATCH/Output/model_pid_trifeature_baselines}"
METHODS=${METHODS:-"gmc:gmc comm:comm clip:clip factorcl:factorcl_heads"}
SEEDS=${SEEDS:-42}
K_SHOT=${K_SHOT:-1}
K_REPEATS=${K_REPEATS:-5}
PER_RECORD=${PER_RECORD:-2}
NULL_PERMS=${NULL_PERMS:-1}
TIME=${TIME:-03:00:00}
DRY=${DRY:-0}

[ -d "$DATA_DIR" ] || { echo "ERROR: no Trifeature data at $DATA_DIR"; exit 1; }
mkdir -p "$OUTROOT"
n=0
for s in $SEEDS; do
  for spec in $METHODS; do
    m=${spec%%:*}; sub=${spec##*:}
    enc="$PARTS/corr00_${sub}_s${s}/${sub}"
    if [ ! -d "$enc" ]; then echo "  missing $enc -- skipped"; continue; fi
    out="$OUTROOT/${m}_s${s}.json"
    if [ -s "$out" ]; then echo "  have $out -- skipped"; continue; fi
    slurm=$(mktemp /tmp/tribase_XXXX.slurm)
    sed -e "s|XX_JOBNAME|tribpid_${m}_s${s}|g" -e "s|XX_TIME|$TIME|g" \
        -e "s|XX_ENC_DIR|$enc|g" -e "s|XX_METHOD|$m|g" -e "s|XX_DATA_DIR|$DATA_DIR|g" \
        -e "s|XX_OUT|$out|g" -e "s|XX_K_SHOT|$K_SHOT|g" -e "s|XX_K_REPEATS|$K_REPEATS|g" \
        -e "s|XX_PER_RECORD|$PER_RECORD|g" -e "s|XX_NULL_PERMS|$NULL_PERMS|g" \
        "$HERE/trifeature_baseline_pid.slurm" > "$slurm"
    if [ "$DRY" = "1" ]; then echo "  would submit tribpid_${m}_s${s}  ($enc)"; else sbatch "$slurm"; fi
    rm -f "$slurm"; n=$((n+1))
  done
done
echo "$n job(s); results -> $OUTROOT"
