#!/bin/bash
# Model PID of PRISM across the preference simplex, Trifeature corr00, all seeds.
#
#   bash pareto_ssl/multibench/pid_analysis/run_prism_trifeature_all.sh
#   SEEDS="42 43" JOBS=2 bash .../run_prism_trifeature_all.sh                # subset
#
# PRISM-enc at lam_club = 0.5 -- the Trifeature arm being reported from 2026-09-17
# (PCG 0.2198 +- 0.0077, best U1 0.2916, dim read-out) -- and the `dim` read-out only,
# which is the read-out every reported number uses. Override with LCS=lc0 / lc1.
#
# Runs from the repo root. Each checkpoint is one process; JOBS of them at a time.
set -u
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
cd "$ROOT"
PY=${PY:-./general_env/bin/python3}
DATA=${DATA:-CoMM/data/tri15_corr00}
PARTS=${PARTS:-$PARTS_DEFAULT}
# Checkpoints and results are kept per modality pair so the M1/M2 results already on
# disk can never be overwritten by a colour-pair run.
PAIR=${PAIR:-M1M2}
PARTS_DEFAULT=pareto_ssl/results_corr_sweep/_parts
[ "$PAIR" != "M1M2" ] && PARTS_DEFAULT=pareto_ssl/results_${PAIR}/_parts
OUTDIR=${OUTDIR:-pareto_ssl/multibench/pid_analysis/results/prism_trifeature$([ "$PAIR" = "M1M2" ] || echo "_$PAIR")}
SEEDS=${SEEDS:-"42 43 44 45 46"}
LCS=${LCS:-"lc05"}
READOUT=dim
OUT_TAG=
# how many times each record is used as M1 (and as M2): 2 -> 5600 eval pairs
PER_RECORD=${PER_RECORD:-2}
NULL_PERMS=${NULL_PERMS:-1}
JOBS=${JOBS:-3}

mkdir -p "$OUTDIR"
echo "[$(date '+%H:%M:%S')] solver check"
$PY pareto_ssl/multibench/pid_analysis/pid_cvx.py || exit 1

jobs_file=$(mktemp)
for lc in $LCS; do for s in $SEEDS; do
    enc="$PARTS/corr00_simclr_simplex_enc_decomp_R_s${s}_${lc}/simclr_simplex_enc_decomp_R"
    out="$OUTDIR/prism_s${s}_${lc}${OUT_TAG}.json"
    if [ ! -d "$enc" ]; then echo "  missing $enc -- skipped"; continue; fi
    if [ -s "$out" ]; then echo "  have $out -- skipped"; continue; fi
    echo "$PY pareto_ssl/multibench/pid_analysis/run_model_pid_prism.py --enc-dir $enc --data-dir $DATA --out $out --readout $READOUT --per-record $PER_RECORD --null-perms $NULL_PERMS --skip-validate > ${out%.json}.log 2>&1" >> "$jobs_file"
done; done

n=$(wc -l < "$jobs_file")
echo "[$(date '+%H:%M:%S')] $n checkpoint(s), $JOBS at a time -> $OUTDIR"
[ "$n" -eq 0 ] && { rm -f "$jobs_file"; exit 0; }
xargs -a "$jobs_file" -P "$JOBS" -I CMD bash -c CMD
rm -f "$jobs_file"

echo "[$(date '+%H:%M:%S')] done. figures:"
for lc in $LCS; do
    files=$(ls "$OUTDIR"/prism_s*_"${lc}${OUT_TAG}".json 2>/dev/null)
    [ -z "$files" ] && continue
    $PY pareto_ssl/multibench/pid_analysis/plot_model_pid.py $files \
        --out "$OUTDIR/model_pid_${lc}${OUT_TAG}.png"
done
