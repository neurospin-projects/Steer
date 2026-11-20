#!/bin/bash
# UR-FUNNY under the STANDARD linear-evaluation protocol (probe fit on TRAIN).
#
# WHY. Reviewer: "the baseline performance on the UR-FUNNY dataset is notably low.
# For example, FactorCL reported an accuracy of over 60%." Every UR-FUNNY number in
# the paper -- ours AND every baseline's -- is produced with the probe fitted on the
# VALID split (`"protocol": "fit_on_valid_top1"`). UR-FUNNY's splits are
#
#     train 8074   valid 1034   test 1058
#
# so that protocol fits a 64-d probe on 1034 rows and, for the lambda-methods, picks
# lambda on a 20% slice of them (~207 rows). FactorCL's published number uses the
# standard protocol: fit on the 8074-row train split. That is 7.8x more probe data,
# which is the obvious candidate explanation for the whole gap -- and it depresses
# the BASELINES as much as it depresses us, so the ranking in the paper may well be
# unaffected while every absolute number moves up.
#
# Two further symptoms that the valid-fit protocol is the problem here, both read off
# the reported curves:
#   * the logistic C saturates at the grid edge on 2 of 5 seeds -- what a probe does
#     when it has too few rows for its width;
#   * lambda is selected on a 20% slice of valid (~207 rows) whose majority class is
#     53.88%, against 50.66% on test. The FULL valid split is 50.19%, i.e. balanced
#     like test -- so this is small-sample selection noise in the slice, not a
#     systematically skewed fitting split. The fitting-set size is the main story.
#
# WHAT THIS RUNS. Nothing is retrained: probe_fit is an evaluation-time choice, and
# every checkpoint already exists at 5 seeds. PRISM goes through the normal two-round
# consensus protocol so lambda* is re-selected under the new protocol (selecting it
# under one protocol and reporting under another would be the same mistake in reverse).
#
#   PRISM     lc025_m5, readout dim, PROBE_FIT=train, 15-lambda sweep + consensus
#   baselines FactorCL / GMC / CoMM / CLIP / Cross+Self, PROBE_FIT=train, matched mode
#
# Cross+Self is included deliberately: it is a published FactorCL-category-2 baseline,
# it already exists at 5 seeds, and the same reviewer calls the number of comparison
# methods limited. Its valid-fit UR-FUNNY score (59.98 +- 1.90) is ABOVE PRISM's, so
# including it is not a free win -- it is the honest thing to do.
#
# WHAT COULD GO AGAINST US, stated up front. In the train-fit numbers that already
# exist on disk for 4 of 5 seeds, GMC gains the most (+5.1, to 60.23) while FactorCL
# gains +1.7. If PRISM gains less than GMC, the standard protocol REVERSES UR-FUNNY's
# ranking. That is a reason to run it, not a reason to pick a protocol by its answer.
# Report whatever comes out.
#
# OUTPUT IS ISOLATED. Both PRISM (OUT_ROOT) and the baselines (PROBE_ROOT) write into
#   $SCRATCH/Output/reprobe_<stamp>_urfunny_probefit/
# so the reported valid-fit curves and the October train-fit baseline probes are left
# untouched and stay available as the comparison column.
#
# Submit with:  bash pareto_ssl/ablations/jeanzay/launch_urfunny_probefit.sh
#   DRY=1 bash ...        # print the submissions and send nothing
#   WHAT=prism bash ...   # prism | baselines | both   (default both)
set -e

DATASET=humor
SEEDS=${SEEDS:-"42 43 44 45 46"}
PROBE_FIT=${PROBE_FIT:-train}
LC=${LC:-lc025}
EXTRA_TAG=${EXTRA_TAG:-_m5}
READOUT=${READOUT:-dim}
WHAT=${WHAT:-both}
DRY=${DRY:-0}
STAMP=${STAMP:-$(date +%Y-%m-%d)}

# The reported protocol is the thing being tested, so running this AT probe_fit=valid
# would just recompute the published column into a new directory.
if [ "$PROBE_FIT" = "valid" ]; then
    echo "REFUSING: PROBE_FIT=valid is the protocol this study exists to question."
    echo "Use train (standard linear evaluation) or trainval. Nothing submitted."
    exit 1
fi

OUTROOT=$SCRATCH/Output/reprobe_${STAMP}_urfunny_probefit
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MB="$SCRIPT_DIR/../../multibench/jeanzay"

cd "$SCRATCH/pareto_ssl_multibench" 2>/dev/null || cd "$SCRIPT_DIR/../../.."

# Each baseline's checkpoints carry a width tag; without it the probe silently reaches a
# differently-sized run. These are the tags the PAPER's UR-FUNNY table reports.
#   FactorCL  _pd7_official  70-d (10 heads x 7), the published recipe
#   GMC/CoMM  _fo64          64-d, width-matched to PRISM
#   CLIP      _pd32          64-d (2 x 32)
#   Cross+Self _pd32         64-d
BASELINES=${BASELINES:-"factorcl:_pd7_official gmc:_fo64 comm:_fo64 clip:_pd32 cross_self:_pd32"}

echo "UR-FUNNY probe-fit study  protocol=$PROBE_FIT  seeds=$SEEDS"
echo "  output root: $OUTROOT"
echo ""

N=0
if [ "$WHAT" = "both" ] || [ "$WHAT" = "prism" ]; then
    echo "--- PRISM ${LC}${EXTRA_TAG}, readout $READOUT, two-round consensus ---"
    CMD="DATASET=$DATASET LC=$LC EXTRA_TAG=$EXTRA_TAG READOUT=$READOUT PROBE_FIT=$PROBE_FIT SEEDS=\"$SEEDS\" OUT_ROOT=$OUTROOT/prism bash $MB/consensus_probe.sh"
    echo "  $CMD"
    if [ "$DRY" != "1" ]; then
        DATASET=$DATASET LC=$LC EXTRA_TAG=$EXTRA_TAG READOUT=$READOUT \
        PROBE_FIT=$PROBE_FIT SEEDS="$SEEDS" OUT_ROOT=$OUTROOT/prism \
          bash "$MB/consensus_probe.sh"
    fi
    N=$((N + 1))
    echo ""
fi

if [ "$WHAT" = "both" ] || [ "$WHAT" = "baselines" ]; then
    echo "--- baselines, matched mode, PROBE_FIT=$PROBE_FIT ---"
    for ENTRY in $BASELINES; do
        M=${ENTRY%%:*}
        TAG=${ENTRY#*:}
        for S in $SEEDS; do
            echo "  [$M$TAG seed$S] PROBE_ROOT=$OUTROOT/baselines PROBE_FIT=$PROBE_FIT bash $MB/launch_probe_baselines.sh --dataset $DATASET --approach 2 --method $M --seed $S --run_tag $TAG"
            if [ "$DRY" != "1" ]; then
                PROBE_ROOT="$OUTROOT/baselines" PROBE_FIT="$PROBE_FIT" \
                  bash "$MB/launch_probe_baselines.sh" --dataset $DATASET --approach 2 \
                       --method $M --seed $S --run_tag $TAG
            fi
            N=$((N + 1))
        done
    done
fi

echo ""
echo "$N submission(s) $([ "$DRY" = 1 ] && echo 'PRINTED (DRY=1, nothing submitted)' || echo made)"
echo "Analyze with:"
echo "  python3 pareto_ssl/ablations/urfunny_probefit_analyze.py <local copy of $OUTROOT>"
