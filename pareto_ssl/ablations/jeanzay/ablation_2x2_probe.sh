#!/bin/bash
# The 2x2 encoder-vs-read-out ablation, one dataset at a time.
#
#                     read-out OFF, two ways           read-out ON (dim, 64-d)
#                     SPLIT (dim_uniform, 64-d)  CONCAT (none, 192-d)
#   enc OFF  none_split                          none_concat          readout_only
#   enc ON   encoder_only_split                  encoder_only_concat  full
#
# TWO fixed read-outs, because they answer different objections:
#
#   SPLIT  `dim_uniform` -- the budget D=64 cut into [22,21,21]. Capacity-matched
#          to `dim`, so Full vs Encoder-only-split isolates the mechanism with the
#          width held constant. This is the four-row table.
#
#   CONCAT `none` -- the whole [R;U1;U2] at full width, 3*64 = 192. NOT capacity
#          matched, and deliberately so: it is the upper-capacity control. It
#          answers "did you cripple the fixed read-out?" -- if a lambda-conditioned
#          encoder still cannot beat a blind one when the read-out hides NOTHING
#          and has 3x the dimensions, the encoder-conditioning null cannot be
#          blamed on the fixed read-out throwing information away.
#
# The clean contrast inside the concat family is WITHIN its column:
# encoder_only_concat - none_concat, both 192-d, differing only in whether lambda
# reaches the encoder. Comparing a 192-d concat arm against 64-d Full mixes width
# with mechanism and is reported only as a capacity reference, never as the ablation.
#
# Both factors are evaluated the SAME way for every cell, through the SAME two-round
# protocol the paper uses (pareto_ssl/multibench/jeanzay/consensus_probe.sh):
#
#   round 1  every seed scores all 15 preferences on VALIDATION
#   round 2  consensus_pick.py reads those curves, picks ONE lambda across seeds,
#            and every seed is re-probed at it -> the reported test number
#
# Round 2 runs with --dependency=afterok and computes the lambda INSIDE the job, so
# test is read exactly once per cell and no lambda is ever chosen on test.
#
# WHAT MAKES THE FOUR CELLS FAIR
#   * total representation width is 64 in all four cells. `dim_uniform` is `dim`'s
#     own largest-remainder allocation with the budget split equally -> [22,21,21],
#     sum 64, same leading coordinates. The full 3x64 concat (`--readout none`) is
#     NOT used here: it would confound the mechanism with capacity.
#   * the preference-weighted loss is ACTIVE in both trained conditions. The blind
#     arm is `loss_only`, never `neither`.
#   * `none_*` and `readout_only` share one checkpoint; `encoder_only_*` and `full`
#     share the other. Nothing else differs within a column.
#   * BOTH checkpoints are retrained by launch_2x2_train.sh through one launcher,
#     so no cell comes from a different state of the code than the others. The
#     paper's reported checkpoints are neither read nor written here; the analyzer
#     prints the published Full row beside the retrained one as a consistency check.
#   * probe_fit is the dataset's reported protocol: valid for MOSEI/UR-FUNNY,
#     train for AV-MNIST (which only reproduces 69.70 that way).
#
# NOTHING IS WRITTEN INTO THE CHECKPOINT TREE. Every JSON lands under
#   $SCRATCH/Output/reprobe_<STAMP>_ablation_2x2/<dataset>/<cell>/<run>/
# so the paper's own readout_dim/ curves stay exactly as they are -- and the `full`
# cell, which re-probes the reported checkpoint, can be diffed against them as a
# reproduction check instead of overwriting them.
#
# Usage
#   DATASET=mosei   bash pareto_ssl/ablations/jeanzay/ablation_2x2_probe.sh
#   DATASET=humor   bash ...
#   DATASET=avmnist bash ...
#   CELLS="full" DATASET=mosei bash ...        # one cell
#   DRY=1 DATASET=mosei bash ...               # print, submit nothing
set -e

DATASET=${DATASET:-mosei}
SEEDS=${SEEDS:-"42 43 44 45 46"}
CELLS=${CELLS:-"none_split none_concat readout_only encoder_only_split encoder_only_concat full"}
STAMP=${STAMP:-$(date +%Y%m%d)}
DRY=${DRY:-0}
APPROACH=5
FILM=simplex_enc_decomp_R
LC=lc025
ARMTAG=_m5
PROJ_DIM=64
ENC_DIM=40
BLIND_ARM=loss_only          # NOT `neither`: see the header
# The encoder-CONDITIONED arm, retrained alongside the blind one by
# launch_2x2_train.sh so that every cell comes from one code state. Both arms live
# under approach5/ablation/, so the paper's own ..._lc025_m5_base_seed* checkpoints
# are never read OR written by this ablation. Set COND_SOURCE=reported to probe the
# paper's checkpoint instead (then Full reproduces the published number exactly,
# but that cell no longer shares a code state with the other five).
COND_ARM=full
COND_SOURCE=${COND_SOURCE:-retrained}
NAME_BASE="simclr_single_per_batch_film${FILM}_loralinear_${LC}"

# ---- per-dataset: the gate key and the reported probe-fit protocol -----------
case "$DATASET" in
    mosei)   GATEKEY=mosei_main ; PROBE_FIT=valid ;;
    humor)   GATEKEY=urfunny    ; PROBE_FIT=valid ;;
    avmnist) GATEKEY=avmnist    ; PROBE_FIT=train ;;
    *) echo "REFUSING: DATASET=$DATASET is not one of the three datasets this"
       echo "ablation covers (mosei humor avmnist)."; exit 1 ;;
esac
PF_SUB=$([ "$PROBE_FIT" = "valid" ] || echo "probefit_${PROBE_FIT}")

ROOT=$SCRATCH/pareto_ssl_multibench
RUNROOT=$SCRATCH/Output/multibench/${DATASET}/approach${APPROACH}
ABLROOT=$RUNROOT/ablation
REPROBE=$SCRATCH/Output/reprobe_${STAMP}_ablation_2x2/${DATASET}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# ---- which checkpoint and which read-out each cell uses ---------------------
cell_encdir_pattern() {   # -> glob for the per-seed checkpoint dirs
    case "$1" in
        none_split|none_concat|readout_only)
            echo "$ABLROOT/${NAME_BASE}_abl${BLIND_ARM}${ARMTAG}_base_seed" ;;
        encoder_only_split|encoder_only_concat|full)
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
        none_split|encoder_only_split)    echo dim_uniform ;;   #  64-d, [22,21,21]
        none_concat|encoder_only_concat)  echo none ;;           # 192-d, full concat
        readout_only|full)                echo dim ;;            #  64-d, lambda-allocated
        *)  echo "UNKNOWN_CELL_$1" ;;
    esac
}

# ---- gate: refuse to probe anything that is not the reported configuration ---
# This is the whole reason the 2026-11-09 wrong-arm bug cannot recur here: the
# checkpoints are checked field-by-field against train_meta.json BEFORE any job is
# submitted, and `set -e` aborts the script on a mismatch.
for C in $CELLS; do
    case "$(cell_readout "$C")" in
        UNKNOWN_CELL_*) echo "REFUSING: '$C' is not a cell of this ablation."
                        echo "  cells: none_split none_concat readout_only"
                        echo "         encoder_only_split encoder_only_concat full"
                        exit 1 ;;
    esac
done

echo "=== gate: $DATASET ($GATEKEY) ==="
for C in $CELLS; do
    PRE=$(cell_encdir_pattern "$C")
    python3 pareto_ssl/ablations/reported_config.py --check "$GATEKEY" "${PRE}4?" \
        || { echo "GATE FAILED for cell '$C' -- nothing submitted."; exit 1; }
done

echo ""
echo "=== $DATASET: probe_fit=$PROBE_FIT  cond_source=$COND_SOURCE  out=$REPROBE ==="
for C in $CELLS; do
    PRE=$(cell_encdir_pattern "$C")
    RO=$(cell_readout "$C")
    echo ""
    echo "--- cell '$C'  readout=$RO"

    # ---- round 1: the 15-preference validation sweep, one job per seed ------
    IDS=""
    for S in $SEEDS; do
        D="${PRE}${S}"
        if [ ! -f "$D/train_meta.json" ]; then
            echo "ERROR: $D has no train_meta.json (training unfinished) -- aborting"
            exit 1
        fi
        O="$REPROBE/$C/$(basename "$D")"
        if [ "$DRY" = "1" ]; then
            echo "    [dry] round1 seed$S  ENC_DIR=$D  OUT_DIR=$O  READOUT=$RO"
            continue
        fi
        JID=$(ENC_DIR="$D" OUT_DIR="$O" DATASET="$DATASET" APPROACH="$APPROACH" \
              FILM="$FILM" PROJ_DIM="$PROJ_DIM" ENC_DIM="$ENC_DIM" READOUT="$RO" \
              PROBE_FIT="$PROBE_FIT" \
              sbatch --parsable --job-name="x1_${DATASET}_${C}_s${S}" \
                     "$SCRIPT_DIR/../../multibench/jeanzay/probe_ckpt.slurm")
        echo "    round1 seed$S -> job $JID"
        IDS="${IDS}${IDS:+:}$JID"
    done
    [ "$DRY" = "1" ] && continue

    # ---- round 2: consensus on validation, then one test read per seed ------
    CHAIN=$(mktemp /tmp/abl2x2_round2_XXXXXX.slurm)
    cat > "$CHAIN" <<EOF
#!/bin/bash
#SBATCH --job-name=x2_${DATASET}_${C}
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=$SCRATCH/Output/logs/%x_%j.out
#SBATCH --error=$SCRATCH/Output/logs/%x_%j.err
set -e
set -x
module purge
cd "$ROOT"
source "\$SCRATCH/env_jeanzay/bin/activate"

LAM=\$(python pareto_ssl/multibench/consensus_pick.py \
        "$REPROBE/$C/*_base_seed*" --readout "$RO" ${PF_SUB:+--sub "$PF_SUB"})
echo "cell $C consensus lambda = \$LAM" \
  | tee -a "$REPROBE/consensus_${C}.txt"
for S in $SEEDS; do
    D="${PRE}\${S}"
    ENC_DIR="\$D" OUT_DIR="$REPROBE/$C/\$(basename \$D)" \
    DATASET="$DATASET" APPROACH="$APPROACH" FILM="$FILM" \
    PROJ_DIM="$PROJ_DIM" ENC_DIM="$ENC_DIM" READOUT="$RO" \
    FIXED_LAM="\$LAM" PROBE_FIT="$PROBE_FIT" \
      sbatch --job-name="x3_${DATASET}_${C}_s\${S}" \
             "$SCRIPT_DIR/../../multibench/jeanzay/probe_ckpt.slurm"
done
EOF
    J2=$(sbatch --parsable --dependency=afterok:"$IDS" "$CHAIN")
    echo "    round2 (consensus + test read) -> job $J2, waits on $IDS"
    rm -f "$CHAIN"
done

echo ""
echo "results    -> $REPROBE/<cell>/<run>/readout_<ro>/${PF_SUB:+${PF_SUB}/}[fixedlam_<lam>/]probe_validation.json"
echo "consensus  -> $REPROBE/consensus_<cell>.txt"
echo "analyse    -> python3 pareto_ssl/ablations/ablation_2x2_analyze.py <pulled reprobe dir>"
