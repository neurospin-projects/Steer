#!/bin/bash
# Submit Trifeature model-PID jobs (one per seed) on Jean-Zay.
#
# Run from the login node inside $SCRATCH/pareto_ssl_multibench.
#
#   bash pareto_ssl/multibench/pid_analysis/jeanzay/launch_model_pid_trifeature.sh
#   VERTICES=1 bash .../launch_model_pid_trifeature.sh    # 3 vertices only, quick check
#   CHUNKS=5 bash .../launch_model_pid_trifeature.sh      # 5 jobs/seed, 3 preferences each
#   SEEDS=42 DRY=1 bash .../launch_model_pid_trifeature.sh
#
# Runs on h100 (the project has no CPU allocation). The solver dominates and never uses
# the GPU, so extra cores help only the encoder and BLAS -- to cut wall-clock, raise
# CHUNKS so each job takes fewer preferences. Chunks of one seed write separate JSONs
# and are merged at plotting time.
#
# Defaults: PRISM-enc lam_club 0.5 (the reported Trifeature arm), `dim` read-out,
# 1-shot probe (probe_shots=1 is what every reported Trifeature number uses; a full
# probe saturates at ~1.0 on all three targets and erases the lambda effect).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="${CODE_ROOT:-$SCRATCH/pareto_ssl_multibench}"
# PAIR=M3,M2 analyses the colour-pair runs: different checkpoint tree, its own output
# root, and the pair passed explicitly (those checkpoints predate train_meta recording it,
# and without the flag the script would decompose M1/M2 images instead).
PAIR=${PAIR:-M1,M2}
PAIR_TAG=$(echo "$PAIR" | tr -d ',')
PARTS_DEFAULT="$CODE_ROOT/pareto_ssl/results_corr_sweep/_parts"
[ "$PAIR_TAG" != "M1M2" ] && PARTS_DEFAULT="$CODE_ROOT/pareto_ssl/results_${PAIR_TAG}/_parts"
PARTS="${PARTS:-$PARTS_DEFAULT}"
DATA_DIR="${DATA_DIR:-$CODE_ROOT/CoMM/data/tri15_corr00}"
OUTROOT_DEFAULT="$SCRATCH/Output/model_pid_trifeature"
[ "$PAIR_TAG" != "M1M2" ] && OUTROOT_DEFAULT="$SCRATCH/Output/model_pid_trifeature_${PAIR_TAG}"
OUTROOT="${OUTROOT:-$OUTROOT_DEFAULT}"

SEEDS=${SEEDS:-"42 43 44 45 46"}
LC=${LC:-lc05}
K_SHOT=${K_SHOT:-1}
K_REPEATS=${K_REPEATS:-5}
PER_RECORD=${PER_RECORD:-2}
NULL_PERMS=${NULL_PERMS:-1}
# grid indices: 14 = (1,0,0) R vertex, 4 = (0,1,0) U1 vertex, 0 = (0,0,1) U2 vertex
LAMBDAS=${LAMBDAS:-all}
[ "${VERTICES:-0}" = "1" ] && LAMBDAS="14,4,0"
CPUS=${CPUS:-24}   # per-GPU share of an h100 node (96 cores / 4 GPUs)
WORKERS=${WORKERS:-8}
CHUNKS=${CHUNKS:-3}          # how many jobs to split the 15 preferences over, per seed
TIME=${TIME:-08:00:00}
[ "${VERTICES:-0}" = "1" ] && TIME=${TIME_V:-02:00:00}
DRY=${DRY:-0}

[ -d "$DATA_DIR" ] || { echo "ERROR: no Trifeature data at $DATA_DIR"; exit 1; }
mkdir -p "$OUTROOT"
n=0
for s in $SEEDS; do
    enc="$PARTS/corr00_simclr_simplex_enc_decomp_R_s${s}_${LC}/simclr_simplex_enc_decomp_R"
    if [ ! -f "$enc/train_meta.json" ]; then echo "  missing $enc -- skipped"; continue; fi
    # preferences for this seed, split into CHUNKS jobs (round-robin keeps each job's
    # mix of cheap vertices and expensive interior points roughly even)
    if [ "$LAMBDAS" = "all" ]; then all_idx=$(seq 0 14); else all_idx=$(echo "$LAMBDAS" | tr ',' ' '); fi
    nchunk=$CHUNKS; [ "${VERTICES:-0}" = "1" ] && nchunk=1
    for c in $(seq 0 $((nchunk-1))); do
        sub=""; k=0
        for i in $all_idx; do
            [ $((k % nchunk)) -eq "$c" ] && sub="${sub:+$sub,}$i"
            k=$((k+1))
        done
        [ -z "$sub" ] && continue
        tag="s${s}_${LC}_k${K_SHOT}"; [ "${VERTICES:-0}" = "1" ] && tag="${tag}_vertices"
        [ "$PAIR_TAG" != "M1M2" ] && tag="${PAIR_TAG}_${tag}"
        pair_arg=""; [ "$PAIR_TAG" != "M1M2" ] && pair_arg="--modality-pair $PAIR"
        [ "$nchunk" -gt 1 ] && tag="${tag}_c${c}"
        out="$OUTROOT/tri_${tag}.json"
        if [ -s "$out" ]; then echo "  have $out -- skipped"; continue; fi
        slurm=$(mktemp /tmp/tri_pid_XXXX.slurm)
        sed -e "s|XX_JOBNAME|tripid_${tag}|g" -e "s|XX_TIME|$TIME|g" -e "s|XX_ENC_DIR|$enc|g" \
            -e "s|XX_DATA_DIR|$DATA_DIR|g" -e "s|XX_OUT|$out|g" -e "s|XX_K_SHOT|$K_SHOT|g" \
            -e "s|XX_K_REPEATS|$K_REPEATS|g" -e "s|XX_PER_RECORD|$PER_RECORD|g" \
            -e "s|XX_NULL_PERMS|$NULL_PERMS|g" -e "s|XX_LAMBDAS|$sub|g" \
            -e "s|XX_CPUS|$CPUS|g" -e "s|XX_WORKERS|$WORKERS|g" \
            -e "s|XX_PAIR_ARG|$pair_arg|g" \
            "$HERE/model_pid_trifeature.slurm" > "$slurm"
        if [ "$DRY" = "1" ]; then echo "  would submit tripid_${tag}  lambdas=$sub"; else sbatch "$slurm"; fi
        rm -f "$slurm"; n=$((n+1))
    done
done
echo "$n job(s); results -> $OUTROOT"
