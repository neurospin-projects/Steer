#!/bin/bash
# BOTH training conditions of the 2x2 encoder-vs-read-out ablation, on all three
# MultiBench datasets, at the reported configuration. 2 arms x 3 datasets x 5 seeds
# = 30 jobs.
#
# WHY TWO ARMS AND NOT ONE. Read-out conditioning is an EVALUATION-time choice, so
# two trained conditions cover all six cells:
#
#                       read-out OFF (split / concat)   read-out ON (dim)
#   encoder OFF  loss_only  None                        Read-out-only
#   encoder ON   full       Encoder-only                Full STEER
#
# The encoder-ON condition could in principle be the paper's own `_lc025_m5`
# checkpoint, which would make the Full cell reproduce the published number by
# construction. It is RETRAINED here instead, deliberately: those reported runs
# were trained at an earlier state of the code, while the blind arm would be
# trained now. Taking one cell of a 2x2 from one code state and the other three
# from another is exactly the kind of asymmetry that makes an ablation arguable.
# Retraining both arms through one launcher, on one day, removes it -- every cell
# then differs only in the mechanism.
#
# THE PAPER'S CHECKPOINTS ARE NOT TOUCHED. `--ablation` redirects output into
# approach5/ablation/ and adds an _abl<arm> tag, so the retrained conditioned arm
# lands at ablation/..._ablfull_m5_base_seed* and the reported
# ..._lc025_m5_base_seed* is left exactly as it is. The published numbers stay
# reproducible from disk, and the analyzer prints the retrained Full cell beside
# them as a consistency check.
#
# WHY `loss_only` AND NOT `neither`. The reviewer asked about two mechanisms:
# lambda in the encoder, and lambda in the R/U allocation. The preference-weighted
# loss is NOT one of them and must be held CONSTANT across all four cells.
#   benchmark_multibench.py:1036  ablation in (neither, loss_only) -> encoder blind
#   benchmark_multibench.py:1038  _uniform_loss = ablation in (neither, lora_only)
# so `loss_only` = blind encoder + preference-weighted loss ACTIVE, which is the
# arm this ablation needs. `neither` would ALSO switch the loss weighting off,
# turning a 2x2 into a 3-factor design. Every earlier MOSEI/Trifeature ablation
# used `neither` as its blind arm; this one deliberately does not.
#
# EVERYTHING ELSE comes from launch_film_fixed.sh, the same launcher that produced
# the reported runs -- so the arms differ in the mechanism and nothing else:
#   --epochs is left at `auto`     -> 200 (mosei) / 100 (humor, avmnist), which is
#                                     exactly what the reported runs record
#   --film simplex_enc_decomp_R    -> implies --preference_schedule annealed
#                                     --num_preferences 5 --annealing_temperature 1.0
#                                     --simplex_side 5, and does NOT pass lora_alpha
#                                     (reported runs have lora_alpha = None)
#   --branches linear              -> loralinear, lora_branches 2, rank 4, lr_mult 10
#   --lam_club 0.25                -> the reported CLUB weight on all three datasets
#   --prefs_per_batch 5            -> the reported _m5 arm. NOT the default 0, which
#                                     means all 15 and is a DIFFERENT family on disk.
#   --ablation loss_only           -> also redirects output into approach5/ablation/,
#                                     so nothing can land near the paper's weights
#
# Output: $SCRATCH/Output/multibench/<ds>/approach5/ablation/
#           simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear
#           _lc025_ablloss_only_m5_base_seed<S>
#
# Submit with:  bash pareto_ssl/ablations/jeanzay/launch_2x2_train.sh
#   DATASETS="avmnist" bash ...    # one dataset
#   DRY=1 bash ...                 # print the commands and submit nothing
set -e

# All three, MOSEI included. MOSEI's ablation/ already holds usable arms from an
# earlier study, but a run submitted here overwrites nothing of the paper's and
# keeps every cell on one code state -- see the header.
DATASETS=${DATASETS:-"mosei humor avmnist"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
# Both arms. `full` = lambda in the encoder; `loss_only` = encoder blind. Both keep
# the preference-weighted loss ACTIVE, which is what this ablation holds constant.
ARMS=${ARMS:-"full loss_only"}
LAM_CLUB=${LAM_CLUB:-0.25}
PREFS_PER_BATCH=${PREFS_PER_BATCH:-5}
DRY=${DRY:-0}

# The reported MultiBench arm is _m5. Submitting at any other M would build a
# different family and the gate would (correctly) refuse to probe it later.
if [ "$PREFS_PER_BATCH" != "5" ]; then
    echo "REFUSING: PREFS_PER_BATCH=$PREFS_PER_BATCH, but every reported MultiBench"
    echo "run is _m5 (prefs_per_batch 5). Nothing submitted."
    exit 1
fi
# `neither` and `lora_only` switch the preference-weighted loss off, which this
# experiment holds fixed. Refuse them rather than silently producing a 3-factor arm.
for A in $ARMS; do
    case "$A" in
        loss_only|full) ;;
        *) echo "REFUSING: ARM=$A changes the LOSS mechanism too. This ablation holds"
           echo "the preference-weighted loss constant; use loss_only (blind encoder)"
           echo "and/or full (conditioned). Nothing submitted."; exit 1 ;;
    esac
done

cd "$SCRATCH/pareto_ssl_multibench" 2>/dev/null || cd "$(dirname "$0")/../../.."

# ---------------------------------------------------------------------------
# Refuse to silently replace a finished run.
#
# benchmark_multibench.py's own guard only fires when the SETTINGS differ, and
# these retrains are config-identical to what is already on disk -- so for MOSEI,
# whose ablation/ holds arms from the earlier mechanism study, it would overwrite
# the weights and rewrite train_meta.json without a word. Those arms are what the
# earlier MOSEI ablation conclusions were computed from, so losing them loses the
# provenance of results already written up.
#
# Archive them first (one command, printed below) or pass OVERWRITE_OK=1 to say
# you genuinely mean to discard them.
# ---------------------------------------------------------------------------
OVERWRITE_OK=${OVERWRITE_OK:-0}
NAME_BASE="simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_lc$(echo "$LAM_CLUB" | tr -d '.')"
EXISTING=""
for DS in $DATASETS; do
    for ARM in $ARMS; do
        for S in $SEEDS; do
            D="$SCRATCH/Output/multibench/$DS/approach5/ablation/${NAME_BASE}_abl${ARM}_m${PREFS_PER_BATCH}_base_seed${S}"
            [ -f "$D/train_meta.json" ] && EXISTING="${EXISTING}  $D"$'\n'
        done
    done
done
if [ -n "$EXISTING" ] && [ "$OVERWRITE_OK" != "1" ]; then
    echo "REFUSING: these target runs already hold a FINISHED training:"
    printf '%s' "$EXISTING"
    echo ""
    echo "A config-identical rerun would overwrite the weights AND train_meta.json."
    echo "Either archive them first:"
    ARCH_STAMP=$(date +%Y%m%d)
    for DS in $DATASETS; do
        A="$SCRATCH/Output/multibench/$DS/approach5/ablation"
        echo "  mv '$A' '${A}_pre2x2_${ARCH_STAMP}' && mkdir -p '$A'"
    done
    echo "or, if you mean to discard them:"
    echo "  OVERWRITE_OK=1 bash pareto_ssl/ablations/jeanzay/launch_2x2_train.sh"
    echo ""
    echo "Nothing submitted."
    exit 1
fi

N=0
for DS in $DATASETS; do
    for ARM in $ARMS; do
        for S in $SEEDS; do
            CMD="bash pareto_ssl/multibench/jeanzay/launch_film_fixed.sh --dataset $DS --approach 5 --seed $S --method simclr --film simplex_enc_decomp_R --branches linear --lam_club $LAM_CLUB --prefs_per_batch $PREFS_PER_BATCH --ablation $ARM --no_probe"
            echo "[$DS $ARM seed$S] $CMD"
            if [ "$DRY" != "1" ]; then $CMD; fi
            N=$((N + 1))
        done
    done
done

echo ""
echo "$N job(s) $([ "$DRY" = 1 ] && echo 'PRINTED (DRY=1, nothing submitted)' || echo submitted)  arms=$ARMS lam_club=$LAM_CLUB M=$PREFS_PER_BATCH"
echo "When they finish, verify before probing:"
for DS in $DATASETS; do
    case "$DS" in
        mosei)   K=mosei_main ;;
        humor)   K=urfunny ;;
        avmnist) K=avmnist ;;
        *)       K="$DS" ;;
    esac
    for ARM in $ARMS; do
        echo "  python3 pareto_ssl/ablations/reported_config.py --check $K \"\$SCRATCH/Output/multibench/$DS/approach5/ablation/*_abl${ARM}_m5_base_seed4?\""
    done
done
