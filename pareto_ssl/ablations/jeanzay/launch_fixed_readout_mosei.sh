#!/bin/bash
# FIXED-READOUT probe (CMU-MOSEI): the same experiment as the Trifeature one.
#
# NO CODE CHANGE IS NEEDED HERE. probe.py has had the lambda-independent read-out
# all along, under the name "none":
#     z = normalize([R ; U1 ; U2])       (probe.py:1084)
# and task_lambda_probe.slurm already forwards READOUT and suffixes the output
# file with _ro<READOUT>, so this cannot overwrite the reported amp/dim results.
#
# One job per ablation arm, so the four arms land in four separate json files
# instead of being pooled into one. Selection is honest: lambda is picked on the
# valid split and reported on test (EVAL_TEST=1), and TEST_ALL_LAM=1 stores the
# whole test curve so a consensus lambda can be applied afterwards without
# re-running anything.
#
# Submit: bash pareto_ssl/ablations/jeanzay/launch_fixed_readout_mosei.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SLURM="$HERE/../../multibench/jeanzay/task_lambda_probe.slurm"
[ -f "$SLURM" ] || { echo "missing $SLURM"; exit 1; }

DATASET="${DATASET:-mosei_multitask}"
APPROACH="${APPROACH:-5}"
FILM="${FILM:-simplex_enc_decomp_R}"
ARMS="${ARMS:-neither loss_only lora_only full}"
# decomp_R runs are enc_dim 40 / proj_dim 64, NOT the slurm's 128 default.
ENC_DIM="${ENC_DIM:-40}"
PROJ_DIM="${PROJ_DIM:-64}"
LCTAG="${LCTAG:-lc025}"
# WHICH TRAINED ARM. The paper's MOSEI table comes from the _m5 arm
# (--prefs_per_batch 5); the untagged "base" dirs are single-preference-per-batch
# (train_meta prefs_per_batch 0 vs 5) and are NOT the reported model. train_meta
# cannot tell them apart -- only this directory tag can -- so it is explicit here.
# ARMTAG=        -> base (single per batch, NOT the paper's arm)
# ARMTAG=_m5     -> the reported arm (default)
ARMTAG="${ARMTAG-_m5}"
STAMP="$(date +%Y%m%d)"

for arm in $ARMS; do
    RUNS="$SCRATCH/Output/multibench/${DATASET}/approach${APPROACH}/ablation/*film${FILM}*loralinear_${LCTAG}_abl${arm}${ARMTAG}_base_seed*"
    OUT="$SCRATCH/Output/reprobe_${STAMP}_fixed_readout_mosei${ARMTAG}/${arm}.json"
    echo "=== $arm"
    echo "    runs: $RUNS"
    echo "    out : $OUT"
    if [ "${DRY_RUN:-0}" = "1" ]; then continue; fi
    # GATE: refuse to submit against anything that is not the reported model.
    # This is the check that would have caught the 2026-11-09 wrong-arm bug, where
    # the base (prefs_per_batch 0) family was probed instead of _m5.
    python3 pareto_ssl/ablations/reported_config.py --check mosei "$RUNS" || exit 1
    mkdir -p "$(dirname "$OUT")"
    RUNS="$RUNS" DATASET="$DATASET" APPROACH="$APPROACH" FILM="$FILM" \
    READOUT=none METRIC=auc EVAL_TEST=1 TEST_ALL_LAM=1 \
    ENC_DIM="$ENC_DIM" PROJ_DIM="$PROJ_DIM" OUT="$OUT" \
        sbatch --job-name="mosei_fixedro_${arm}" \
               --export=ALL,RUNS,DATASET,APPROACH,FILM,READOUT,METRIC,EVAL_TEST,TEST_ALL_LAM,ENC_DIM,PROJ_DIM,OUT \
               "$SLURM"
done
echo
echo "4 jobs submitted. Analyse with:"
echo "  python3 pareto_ssl/ablations/fixed_readout_analyze.py --mosei \$SCRATCH/Output/reprobe_${STAMP}_fixed_readout_mosei${ARMTAG}"
