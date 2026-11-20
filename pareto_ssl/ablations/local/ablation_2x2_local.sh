#!/bin/bash
# The 2x2 encoder-vs-read-out ablation, run END TO END on the local machine.
#
# This is launch_2x2_all.sh + ablation_2x2_probe.sh fused and de-SLURM-ed. The
# experiment, the cells, the gate and the two-round protocol are UNCHANGED:
#
#                     read-out OFF, two ways           read-out ON (dim, 64-d)
#                     SPLIT (dim_uniform, 64-d)  CONCAT (none, 192-d)
#   enc OFF  none_split                          none_concat          readout_only
#   enc ON   encoder_only_split                  encoder_only_concat  full
#
#   round 1  every seed scores all 15 preferences on VALIDATION
#   round 2  consensus_pick.py reads those curves, picks ONE lambda across seeds,
#            and every seed is re-probed at it -> the reported test number
#
# Only the EXECUTION differs from the Jean-Zay path:
#   sbatch per seed            -> a local worker pool of $JOBS concurrent probes
#   --dependency=afterok       -> round 2 simply runs after round 1 returns
#   $SCRATCH/env_jeanzay       -> $PROG/general_env (torch 2.6.0+cu124, sklearn 1.8)
#   $SCRATCH/Output/multibench -> $PROG/jeanzay_backup/Output/multibench (the mirror)
#   $SCRATCH/Output/reprobe_*  -> $PROG/Output_local/reprobe_*
#
# WHY THAT IS SOUND, AND WHERE IT IS NOT. All six cells are probed by the same
# interpreter against the same weights, so every contrast the ablation actually
# reports -- Full vs Encoder-only, Read-out-only vs None, the concat column, the
# capacity reference -- is internally consistent regardless of which machine ran
# it. What is NOT guaranteed is the analyzer's cross-machine consistency check of
# the retrained `full` cell against the PUBLISHED row, which was produced by the
# Jean-Zay environment: local sklearn is 1.8.0 and probes are mildly sensitive to
# the solver. Read a gap there as "different environment" before reading it as
# "different model", and confirm on Jean-Zay if it matters.
#
# AV-MNIST IS NOT INCLUDED. Its training jobs died on 2026-11-09 (all ten run dirs
# hold only tb/, no weights, no train_meta.json), so the dataset has no checkpoints
# to probe. DATASETS defaults to the two that finished. Passing avmnist is allowed
# and will simply fail the readiness check by name rather than silently.
#
# NOTHING IS WRITTEN INTO THE CHECKPOINT TREE -- every JSON lands under
#   $PROG/Output_local/reprobe_<STAMP>_ablation_2x2/<dataset>/<cell>/<run>/
#
# RESUMABLE. A probe whose output JSON already exists is skipped, so an interrupted
# run continues where it stopped. FORCE=1 re-probes everything.
#
# Usage
#   bash pareto_ssl/ablations/local/ablation_2x2_local.sh
#   DRY=1 bash ...                    # readiness + the full plan, run nothing
#   DATASETS=humor bash ...           # one dataset
#   CELLS="full" bash ...             # one cell
#   JOBS=6 bash ...                   # more concurrency (default 4)
set -e

PROG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${PY:-$PROG/general_env/bin/python}"
# The gate and the consensus pick are stdlib+numpy, so they run on the system
# python: that avoids paying general_env's ~6 min cold torch/TF import for a job
# that reads JSON.
SYSPY="${SYSPY:-python3}"

DATASETS=${DATASETS:-"mosei humor"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
# The reviewer table is the FIXEDPCA pair + readout_only + full (all 64-d, and the
# fixed read-out is a lambda-independent joint PCA of the whole 192-d [R;U1;U2],
# so it is not handicapped by leading-coordinate truncation the way dim_uniform is).
# The split/concat/fixedrand cells stay as diagnostics: split answers "was the old
# fixed control crippled by truncation?", concat is the upper-capacity reference,
# fixedrand checks the PCA basis is not itself doing the work.
CELLS=${CELLS:-"none_fixedpca encoder_only_fixedpca readout_only full none_split encoder_only_split none_concat encoder_only_concat none_fixedrand encoder_only_fixedrand"}
STAMP=${STAMP:-$(date +%Y%m%d)}
JOBS=${JOBS:-4}
THREADS=${THREADS:-8}
FORCE=${FORCE:-0}
DRY=${DRY:-0}
DEVICE=${DEVICE:-cuda}

CKPT_ROOT=${CKPT_ROOT:-$PROG/jeanzay_backup/Output/multibench}
OUT_ROOT=${OUT_ROOT:-$PROG/Output_local/reprobe_${STAMP}_ablation_2x2}

APPROACH=5
FILM=simplex_enc_decomp_R
LC=lc025
ARMTAG=_m5
PROJ_DIM=64
ENC_DIM=40
BLIND_ARM=loss_only          # NOT `neither`: that would switch the loss weighting off too
COND_ARM=full
# The THIRD encoder level, used only by the `neither_*` cells below. `neither`
# removes lambda from the encoder AND from the loss weighting, so an arm trained
# with it has never seen a preference at any point. It is deliberately NOT part
# of the 2x2 (that design holds the loss weighting fixed and varies one factor at
# a time); it is the unconditioned-SSL reference the 2x2 is measured against.
UNCOND_ARM=neither
COND_SOURCE=${COND_SOURCE:-retrained}
NAME_BASE="simclr_single_per_batch_film${FILM}_loralinear_${LC}"
RUNNER="$PROG/pareto_ssl/ablations/local/probe_ckpt_local.sh"

cd "$PROG"

# --------------------------------------------------------------------------
# cell -> checkpoint prefix / read-out.  Byte-for-byte the same mapping as
# jeanzay/ablation_2x2_probe.sh, with $RUNROOT taken from the local mirror.
# --------------------------------------------------------------------------
cell_encdir_pattern() {   # $1 = cell, $2 = dataset
    local RUNROOT="$CKPT_ROOT/$2/approach$APPROACH"
    local ABLROOT="$RUNROOT/ablation"
    case "$1" in
        none_split|none_concat|none_fixedpca|none_fixedrand|readout_only)
            echo "$ABLROOT/${NAME_BASE}_abl${BLIND_ARM}${ARMTAG}_base_seed" ;;
        neither_concat|neither_fixedpca|neither_fixedrand|neither_split|neither_dim)
            echo "$ABLROOT/${NAME_BASE}_abl${UNCOND_ARM}${ARMTAG}_base_seed" ;;
        encoder_only_split|encoder_only_concat|encoder_only_fixedpca|encoder_only_fixedrand|full)
            if [ "$COND_SOURCE" = "reported" ]; then
                echo "$RUNROOT/${NAME_BASE}${ARMTAG}_base_seed"
            else
                echo "$ABLROOT/${NAME_BASE}_abl${COND_ARM}${ARMTAG}_base_seed"
            fi ;;
        *)  echo "UNKNOWN_CELL_$1" ;;
    esac
}
cell_readout() {
    case "$1" in
        none_fixedpca|encoder_only_fixedpca)   echo fixed_pca ;;  #  64-d, joint PCA of 192, lambda-FREE
        none_fixedrand|encoder_only_fixedrand) echo fixed_rand ;; #  64-d, seeded random proj, lambda-FREE
        none_split|encoder_only_split)    echo dim_uniform ;;   #  64-d, [22,21,21] leading coords
        none_concat|encoder_only_concat)  echo none ;;           # 192-d, full concat
        readout_only|full)                echo dim ;;            #  64-d, lambda-allocated
        neither_fixedpca)                 echo fixed_pca ;;      #  64-d, lambda-FREE
        neither_fixedrand)                echo fixed_rand ;;     #  64-d, lambda-FREE
        neither_split)                    echo dim_uniform ;;    #  64-d, [22,21,21]
        neither_concat)                   echo none ;;           # 192-d, full concat
        neither_dim)                      echo dim ;;            #  64-d, lambda-allocated
        *)  echo "UNKNOWN_CELL_$1" ;;
    esac
}
dataset_gatekey() {
    case "$1" in
        mosei)   echo mosei_main ;;
        humor)   echo urfunny ;;
        avmnist) echo avmnist ;;
        # The `mosei` gate entry IS mosei_multitask (reported_config.py:58) -- the
        # 7-label build. Do not route it to `mosei_main`, which is the DIFFERENT
        # single-label `mosei` dataset tag.
        mosei_multitask) echo mosei ;;
        *)       echo UNKNOWN_DATASET_"$1" ;;
    esac
}
dataset_probefit() {   # the dataset's REPORTED protocol, not a free choice
    case "$1" in
        mosei|humor|mosei_multitask) echo valid ;;
        avmnist)     echo train ;;
        *)           echo UNKNOWN ;;
    esac
}
# Multitask datasets probe one LABEL per invocation, and each label picks its own
# consensus lambda -- that per-task divergence is the thing the multitask build
# exists to measure, so a lambda shared across tasks would destroy the experiment.
# `-` is the single-task sentinel: no --task flag, no task_<t> path component.
dataset_tasks() {
    case "$1" in
        mosei_multitask) echo "${TASKS:-sad happy disgust}" ;;
        *)               echo "-" ;;
    esac
}
# sad/happy/disgust are 18-28% positive, so plain accuracy is beaten by a constant
# predictor and selecting on it is meaningless. probe.py already switches its OWN
# argmax to balanced accuracy when the majority class clears 60% (probe.py:1919);
# this makes consensus_pick.py agree with it instead of selecting on val_acc_pct.
dataset_selkey() {
    case "$1" in
        mosei_multitask) echo val_bacc_pct ;;
        *)               echo val_acc_pct ;;
    esac
}

for C in $CELLS; do
    case "$(cell_readout "$C")" in
        UNKNOWN_CELL_*) echo "REFUSING: '$C' is not a cell of this ablation."
                        echo "  cells: none_split none_concat readout_only"
                        echo "         encoder_only_split encoder_only_concat full"
                        exit 1 ;;
    esac
done
for DS in $DATASETS; do
    case "$(dataset_gatekey "$DS")" in
        UNKNOWN_DATASET_*) echo "REFUSING: DATASET=$DS is not one of mosei humor avmnist mosei_multitask."
                           exit 1 ;;
    esac
done

# --------------------------------------------------------------------------
# Environment preflight. A missing interpreter or a CPU-only torch would
# otherwise surface 120 jobs later, as 120 identical tracebacks.
# --------------------------------------------------------------------------
echo "=== preflight ==="
[ -x "$PY" ] || { echo "REFUSING: no interpreter at $PY"; exit 1; }
if [ "$DRY" != "1" ]; then
    "$PY" - <<'PY' || { echo "REFUSING: $PY cannot run the probe (see above)."; exit 1; }
import sys
import torch, sklearn
print("  torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| sklearn", sklearn.__version__)
if not torch.cuda.is_available():
    print("  NO GPU VISIBLE -- pass DEVICE=cpu if you really mean to run on CPU")
    sys.exit(1)
print("  gpu  ", torch.cuda.get_device_name(0))
PY
fi
echo "  out  $OUT_ROOT"
echo "  ckpt $CKPT_ROOT"

# --------------------------------------------------------------------------
# Readiness, exactly as launch_2x2_all.sh reports it: a dataset is usable only
# if BOTH arms are complete at every seed.
# --------------------------------------------------------------------------
echo ""
echo "=== readiness: does each dataset have BOTH checkpoints? ==="
READY=""; NOTREADY=""
for DS in $DATASETS; do
    OK=1; LINE=""
    for ARM in "$COND_ARM" "$BLIND_ARM"; do
        N=0
        for S in $SEEDS; do
            D="$CKPT_ROOT/$DS/approach$APPROACH/ablation/${NAME_BASE}_abl${ARM}${ARMTAG}_base_seed${S}"
            [ -f "$D/train_meta.json" ] && N=$((N + 1))
        done
        LINE="$LINE  $ARM=$N/$(echo $SEEDS | wc -w)"
        [ "$N" = "$(echo $SEEDS | wc -w)" ] || OK=0
    done
    printf '  %-10s%s' "$DS" "$LINE"
    if [ "$OK" = "1" ]; then echo "   READY"; READY="$READY $DS"
    else echo "   NOT READY"; NOTREADY="$NOTREADY $DS"; fi
done
if [ -n "${NOTREADY// /}" ]; then
    echo ""
    echo "NOT READY:${NOTREADY}"
    echo "  these datasets have no complete pair of arms to probe."
fi
if [ -z "${READY// /}" ]; then
    echo ""
    echo "nothing to do. Aborting."
    exit 1
fi

# --------------------------------------------------------------------------
# Gate: field-by-field against train_meta.json, BEFORE a single probe runs.
# This is what makes the 2026-11-09 wrong-arm bug impossible to repeat.
# --------------------------------------------------------------------------
echo ""
for DS in $READY; do
    GATEKEY=$(dataset_gatekey "$DS")
    echo "=== gate: $DS ($GATEKEY) ==="
    for C in $CELLS; do
        PRE=$(cell_encdir_pattern "$C" "$DS")
        "$SYSPY" pareto_ssl/ablations/reported_config.py --check "$GATEKEY" "${PRE}4?" >/dev/null \
            || { echo "GATE FAILED for $DS cell '$C' -- nothing run."; exit 1; }
        echo "  ok  $C"
    done
done

# --------------------------------------------------------------------------
# The worker pool.
# --------------------------------------------------------------------------
LOGDIR="$OUT_ROOT/logs"
FAILDIR="$OUT_ROOT/.failed"
mkdir -p "$LOGDIR" "$FAILDIR"
# Sentinels are per-INVOCATION state, not results. Left behind from an earlier
# attempt they would abort this one after its first cell even if nothing failed.
rm -f "$FAILDIR"/* 2>/dev/null || true
NRUN=0; NSKIP=0

pool_wait() {   # block until fewer than $JOBS children are running
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
}

submit() {   # $1 enc_dir  $2 out_dir  $3 readout  $4 probe_fit  $5 fixed_lam  $6 dataset  $7 tag  $8 task
    local ENC="$1" OUT="$2" RO="$3" PF="$4" LAM="$5" DS="$6" TAG="$7" TK="${8:--}"
    # where probe.py will put it:
    #   readout_<ro> / [probefit_<pf>] / [fixedlam_<a_b_c>] / [task_<t>]
    # task_<t> is LAST because probe.py applies _task_dir() inside the per-task
    # loop, after out_dir has already been extended by readout/proto/fixedlam
    # (probe.py:2955-2975 then :3080).
    local EXP="$OUT/readout_$RO"
    [ "$PF" != "valid" ] && EXP="$EXP/probefit_$PF"
    [ -n "$LAM" ] && EXP="$EXP/fixedlam_${LAM//,/_}"
    [ "$TK" != "-" ] && EXP="$EXP/task_$TK"
    EXP="$EXP/probe_validation.json"
    if [ -f "$EXP" ] && [ "$FORCE" != "1" ]; then
        echo "    skip  $TAG  (exists)"
        NSKIP=$((NSKIP + 1)); return 0
    fi
    if [ "$DRY" = "1" ]; then
        echo "    [dry] $TAG  readout=$RO fit=$PF lam=${LAM:-argmax} task=$TK"
        echo "          ENC=$ENC"
        echo "          OUT=$OUT"
        NRUN=$((NRUN + 1)); return 0
    fi
    pool_wait
    (
        # `env` and not a bare assignment prefix: bash decides at PARSE time which
        # leading words are assignments, and ${LAM:+...} is not one syntactically.
        # With FIXED_LAM unset that word vanishes and the next assignment would be
        # taken as the command name ("THREADS=8: command not found").
        if env ENC_DIR="$ENC" OUT_DIR="$OUT" DATASET="$DS" APPROACH="$APPROACH" \
           FILM="$FILM" PROJ_DIM="$PROJ_DIM" ENC_DIM="$ENC_DIM" READOUT="$RO" \
           PROBE_FIT="$PF" THREADS="$THREADS" DEVICE="$DEVICE" \
           ${LAM:+FIXED_LAM="$LAM"} \
           $([ "$TK" != "-" ] && echo TASK="$TK") \
           bash "$RUNNER" > "$LOGDIR/$TAG.log" 2>&1; then
            echo "    done  $TAG"
        else
            echo "    FAIL  $TAG  -> $LOGDIR/$TAG.log"
            touch "$FAILDIR/$TAG"
        fi
    ) &
    echo "    start $TAG  ($(jobs -rp | wc -l)/$JOBS running)"
    NRUN=$((NRUN + 1))
}

# --------------------------------------------------------------------------
# Run it: per dataset, per cell, round 1 -> consensus -> round 2.
#
# The cell is the synchronisation unit, as on Jean-Zay: round 2 needs all five of
# that cell's validation curves and nothing else, so cells are processed in turn
# while the five seeds inside a round go in parallel.
# --------------------------------------------------------------------------
for DS in $READY; do
    PF=$(dataset_probefit "$DS")
    PF_SUB=$([ "$PF" = "valid" ] || echo "probefit_${PF}")
    TASKLIST=$(dataset_tasks "$DS")
    SELKEY=$(dataset_selkey "$DS")
    REPROBE="$OUT_ROOT/$DS"
    echo ""
    echo "############ $DS  (probe_fit=$PF  select_on=$SELKEY  cond_source=$COND_SOURCE) ############"
    [ "$TASKLIST" != "-" ] && echo "   tasks: $TASKLIST  (one consensus lambda EACH)"
    for C in $CELLS; do
        PRE=$(cell_encdir_pattern "$C" "$DS")
        RO=$(cell_readout "$C")
        echo ""
        echo "--- cell '$C'  readout=$RO"

        # The task is a synchronisation unit just like the cell: round 2 of task
        # `sad` needs that task's five curves and nothing else, and its lambda is
        # its own. Single-label datasets run this loop exactly once with TK=-.
        for TK in $TASKLIST; do
            TSUF=$([ "$TK" = "-" ] || echo "_${TK}")
            # `cmd && echo` as a bare statement returns 1 when the test is false,
            # and `set -e` (line 50) then kills the script. TK is "-" for every
            # single-label dataset, so both lines below must be written as `if`:
            # as `&&` they aborted mosei/humor/avmnist right after the first cell
            # header, while mosei_multitask (TK never "-") ran fine and hid it.
            SUB=$(printf '%s' "$PF_SUB"; if [ "$TK" != "-" ]; then printf '%s' "${PF_SUB:+/}task_$TK"; fi)
            if [ "$TK" != "-" ]; then echo "    task '$TK'"; fi

            # ---- round 1: the 15-preference validation sweep ------------------
            for S in $SEEDS; do
                D="${PRE}${S}"
                [ -f "$D/train_meta.json" ] || { echo "ERROR: $D unfinished -- aborting"; exit 1; }
                submit "$D" "$REPROBE/$C/$(basename "$D")" "$RO" "$PF" "" "$DS" \
                       "r1_${DS}_${C}${TSUF}_s${S}" "$TK"
            done
            wait
            if [ -n "$(ls -A "$FAILDIR" 2>/dev/null)" ]; then
                echo ""
                echo "ABORTING: round 1 failed for:"; ls "$FAILDIR" | sed 's/^/    /'
                echo "A consensus lambda picked from an incomplete set of seeds is not the"
                echo "protocol. Fix the failures, then re-run (finished probes are skipped)."
                exit 1
            fi
            [ "$DRY" = "1" ] && { echo "    [dry] consensus + round 2 for '$C'$TSUF"; continue; }

            # ---- round 2: consensus on validation, then ONE test read per seed --
            LAM=$("$SYSPY" pareto_ssl/multibench/consensus_pick.py \
                    "$REPROBE/$C/*_base_seed*" --readout "$RO" \
                    --key "$SELKEY" ${SUB:+--sub "$SUB"})
            echo "    consensus lambda = $LAM"
            echo "cell $C${TSUF} consensus lambda = $LAM" >> "$REPROBE/consensus_${C}${TSUF}.txt"
            for S in $SEEDS; do
                D="${PRE}${S}"
                submit "$D" "$REPROBE/$C/$(basename "$D")" "$RO" "$PF" "$LAM" "$DS" \
                       "r2_${DS}_${C}${TSUF}_s${S}" "$TK"
            done
            wait
            if [ -n "$(ls -A "$FAILDIR" 2>/dev/null)" ]; then
                echo ""
                echo "ABORTING: round 2 failed for:"; ls "$FAILDIR" | sed 's/^/    /'
                exit 1
            fi
        done
    done
done

echo ""
echo "============================================================"
echo "$NRUN probe(s) $([ "$DRY" = 1 ] && echo 'PLANNED (DRY=1, nothing run)' || echo run), $NSKIP skipped as already present"
echo "results   -> $OUT_ROOT/<dataset>/<cell>/<run>/readout_<ro>/[fixedlam_<lam>/]probe_validation.json"
echo "consensus -> $OUT_ROOT/<dataset>/consensus_<cell>.txt"
echo "logs      -> $LOGDIR"
echo ""
echo "analyse with:"
echo "  cd $PROG && python3 pareto_ssl/ablations/ablation_2x2_analyze.py $OUT_ROOT"
