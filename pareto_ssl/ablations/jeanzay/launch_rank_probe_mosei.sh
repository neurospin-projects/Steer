#!/bin/bash
# Probe the MOSEI LoRA-RANK runs that are already trained but never scored.
#
# Those run dirs hold checkpoints and train_meta.json only -- no probe output --
# so the rank sweep currently has a strength knob with no accuracy attached.
#
# ONE JOB PER RANK, deliberately: task_lambda_probe keys its curves by
# "<seed>/<task>", so globbing several ranks into a single job would file them all
# under seed 42 and silently overwrite each other.
#
# Protocol is the REPORTED one (readout=dim, AUC, lambda picked on valid and read
# once off test), so these numbers sit directly beside the existing r4 arm.
#
# CAVEAT: one seed per rank. This can see a large effect and cannot see a small
# one. The Trifeature rank sweep had 3 seeds per rank.
#
# Submit: bash pareto_ssl/ablations/jeanzay/launch_rank_probe_mosei.sh
#   DRY_RUN=1 to print only.  VARIANTS="full full_r8" to restrict.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SLURM="$HERE/../../multibench/jeanzay/task_lambda_probe.slurm"
[ -f "$SLURM" ] || { echo "missing $SLURM"; exit 1; }

DATASET="${DATASET:-mosei_multitask}"
APPROACH="${APPROACH:-5}"
FILM="${FILM:-simplex_enc_decomp_R}"
READOUT="${READOUT:-dim}"
ENC_DIM="${ENC_DIM:-40}"
PROJ_DIM="${PROJ_DIM:-64}"
PRE="simclr_single_per_batch_film${FILM}_loralinear_lc025_abl"
# The one-factor family: rank varies, lr_mult fixed at 10, alpha unset (scale 1.0).
VARIANTS="${VARIANTS:-full full_r8 full_r16 full_r32}"
STAMP="$(date +%Y%m%d)"
BASE="$SCRATCH/Output/reprobe_${STAMP}_rank_probe_mosei"

for v in $VARIANTS; do
    # VARIANTS already carry the arm name ("full", "full_r8", ...), and the dirs
    # are "...ablfull_base", "...ablfull_r8_base", so PRE+v concatenates directly.
    RUNS="$SCRATCH/Output/multibench/${DATASET}/approach${APPROACH}/ablation/${PRE}${v}_base_seed42"
    OUT="$BASE/${v}.json"
    echo "=== $v"
    echo "    runs: $RUNS"
    echo "    out : $OUT"
    if [ "${DRY_RUN:-0}" = "1" ]; then continue; fi
    # A glob that matches nothing is an ERROR, not a skip. Silently skipping is
    # how a wrong path goes unnoticed: the launcher prints a tidy summary, submits
    # fewer jobs than you think, and nothing says so.
    if ! ls -d $RUNS >/dev/null 2>&1; then
        echo "    ERROR: no run dir matches this glob"; exit 1
    fi
    # GATE: lora_rank is the manipulated variable here and is declared as such;
    # everything else must still equal the reported run. NOTE the MOSEI rank runs
    # were trained off the BASE arm (prefs_per_batch 0), so this gate FAILS on them
    # until they are retrained at prefs_per_batch 5 -- which is correct, and is why
    # ALLOW_PREFS exists rather than the check being quietly dropped.
    _allow="lora_rank lora_alpha"
    [ "${ALLOW_PREFS:-0}" = "1" ] && _allow="$_allow prefs_per_batch"
    python3 pareto_ssl/ablations/reported_config.py --check mosei --allow $_allow -- "$RUNS" || exit 1
    mkdir -p "$BASE"
    RUNS="$RUNS" DATASET="$DATASET" APPROACH="$APPROACH" FILM="$FILM" \
    READOUT="$READOUT" METRIC=auc EVAL_TEST=1 TEST_ALL_LAM=1 \
    ENC_DIM="$ENC_DIM" PROJ_DIM="$PROJ_DIM" OUT="$OUT" \
        sbatch --job-name="mosei_rankprobe_${v}" \
               --export=ALL,RUNS,DATASET,APPROACH,FILM,READOUT,METRIC,EVAL_TEST,TEST_ALL_LAM,ENC_DIM,PROJ_DIM,OUT \
               "$SLURM"
done
echo
echo "Analyse with:"
echo "  python3 pareto_ssl/ablations/fixed_readout_analyze.py --mosei $BASE"
