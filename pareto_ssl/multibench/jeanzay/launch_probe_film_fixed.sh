#!/bin/bash
# Probe the film-fixed runs from launch_film_fixed.sh
#
# Usage: bash launch_probe_film_fixed.sh [--flag value ...]
#   --dataset  : mosi | humor | mustard | mosei | mosei_multitask | avmnist |
#                enrico | all | allnew
#                (all = mosi humor mustard;  allnew = mosei avmnist enrico)
#                mosei_multitask sweeps all 5 labels in one probe job.
#   --time     : SLURM walltime (default 30 min; 2 h for mosei_multitask)
#   --approach : 1 | 2 | 3 | 4 | 5               (default: 2)
#   --seed     : int                              (default: 42)
#   --method   : simclr | factorcl | comm | all   (default: all)
#   --film     : none | token | full | proj | all (default: all)
#   --mode     : validation | validation_cv | fewshot | fixed | all (default: validation)
#   --branches : curve | linear | all             (default: curve, approach 4/5 only)
#   --fix      : nofix | fix2 | ...              (default: nofix)
#   --arch     : factorcl_based | comm_based      (default: factorcl_based)
#
# Examples:
#   bash launch_probe_film_fixed.sh --dataset all --approach 2 --seed 42
#   bash launch_probe_film_fixed.sh --dataset all --method comm --mode fixed --arch comm_based
#   bash launch_probe_film_fixed.sh --dataset all --approach 4 --method simclr --film proj --mode validation --branches curve
#   bash launch_probe_film_fixed.sh --dataset humor --approach 4 --method simclr --film proj --mode validation --fix fix2
set -e

DATASET="humor"
APPROACH="2"
SEED="42"
METHOD_FILTER="all"
FILM_FILTER="all"
MODE_FILTER="validation"
BRANCHES_FILTER="curve"
FIX_TAG="nofix"
PROJ_DIM=""        # capacity-sweep suffixes: must match the TRAINING run dir name
LAM_CLUB=""        # simplex_enc_decomp_R ablations live in a _lc<val> dir
# Mechanism-ablation arm. _run_suffix() here MUST match launch_film_fixed.sh
# exactly (see the banner above it), or a re-probe looks in a directory the
# training run never wrote.
ABLATION=""
FUSION_HIDDEN=""   # gmc/comm capacity-matched runs live in a _fh<W>_fo<D> dir
FUSION_OUT=""
ENC_WIDTH=""       # (the width itself is read from train_meta.json)
ARCH="factorcl_based"
LORA_LAYERS="3"
LORA_RANK="4"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)      DATASET="$2";        shift 2 ;;
        --time)         TIME="$2";           shift 2 ;;
        --approach)     APPROACH="$2";       shift 2 ;;
        --seed)         SEED="$2";           shift 2 ;;
        --method)       METHOD_FILTER="$2";  shift 2 ;;
        --film)         FILM_FILTER="$2";    shift 2 ;;
        --mode)         MODE_FILTER="$2";    shift 2 ;;
        --branches)     BRANCHES_FILTER="$2"; shift 2 ;;
        --fix)          FIX_TAG="$2";        shift 2 ;;
        --proj_dim)     PROJ_DIM="$2";       shift 2 ;;
        --lam_club)     LAM_CLUB="$2";       shift 2 ;;
        --ablation)     ABLATION="$2";       shift 2 ;;
        --fusion_hidden) FUSION_HIDDEN="$2"; shift 2 ;;
        --fusion_out)   FUSION_OUT="$2";     shift 2 ;;
        --enc_width)    ENC_WIDTH="$2";      shift 2 ;;
        --arch)         ARCH="$2";           shift 2 ;;
        --lora_layers)  LORA_LAYERS="$2";    shift 2 ;;
        --lora_rank)    LORA_RANK="$2";      shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/probe_template.slurm"

# ------------------------------------------------------------------ #
# SINGLE SOURCE OF TRUTH for the run suffix embedded in output paths. #
# Must match _run_suffix() in launch_film_fixed.sh exactly.           #
# Returns the part between _film{FILM} and _{TAG}_seed{SEED}.         #
# e.g. ap4/5 curve fix3 -> "_loracurve_fix3"                         #
#      ap4/5 linear      -> "_loralinear"                             #
#      ap3   fix2        -> "_fix2"                                   #
#      ap1/2 no-fix      -> ""                                        #
# ------------------------------------------------------------------ #
_run_suffix() {
    local BRANCHES=$1 FIX_SUFFIX=$2
    if [ "$APPROACH" = "4" ] || [ "$APPROACH" = "5" ]; then
        echo "_lora${BRANCHES}${FIX_SUFFIX}"
    elif [ -n "$FIX_SUFFIX" ]; then
        echo "$FIX_SUFFIX"
    else
        echo ""
    fi
}

_submit() {
    local METHOD=$1 FILM=$2 TAG=$3 MODE=$4 DS=$5 BRANCHES=$6
    [ "$FILM_FILTER" = "all" ] || [ "$FILM_FILTER" = "$FILM" ] || return 0
    [ "$MODE_FILTER" = "all" ] || [ "$MODE_FILTER" = "$MODE" ] || return 0

    local FIX_SUFFIX LORA_TAG ARCH_SUFFIX LL_SUFFIX
    FIX_SUFFIX=$([ "$FIX_TAG" = "nofix" ] && echo "" || echo "_${FIX_TAG}")
    [ -n "$PROJ_DIM" ]  && FIX_SUFFIX="${FIX_SUFFIX}_pd${PROJ_DIM}"
    [ -n "$LAM_CLUB" ] && FIX_SUFFIX="${FIX_SUFFIX}_lc$(echo "$LAM_CLUB" | tr -d ".")"
    [ -n "$ABLATION" ] && FIX_SUFFIX="${FIX_SUFFIX}_abl${ABLATION}"
    [ -n "$FUSION_HIDDEN" ] && FIX_SUFFIX="${FIX_SUFFIX}_fh${FUSION_HIDDEN}"
    [ -n "$FUSION_OUT" ]    && FIX_SUFFIX="${FIX_SUFFIX}_fo${FUSION_OUT}"
    [ -n "$ENC_WIDTH" ] && FIX_SUFFIX="${FIX_SUFFIX}_ew${ENC_WIDTH}"
    [ "$LORA_RANK" != "4" ] && FIX_SUFFIX="${FIX_SUFFIX}_r${LORA_RANK}"
    LORA_TAG=$(_run_suffix "$BRANCHES" "$FIX_SUFFIX")
    ARCH_SUFFIX=$([ "$ARCH" = "comm_based" ] && echo "_cb" || echo "")
    LL_SUFFIX=$([ "$LORA_LAYERS" = "3" ] && echo "" || echo "_ll${LORA_LAYERS}")

    local TMP=$(mktemp /tmp/probe_filmfix_XXXXXX.slurm)
    # mosei_multitask probes 5 labels x 3 readouts in one job instead of 1 x 3,
    # so the historical 30 min ceiling would kill it partway. Everything else keeps
    # the old budget; --time overrides either way.
    local PTIME="$TIME"
    if [ -z "$PTIME" ]; then
        case "$DS" in
            mosei_multitask) PTIME="02:00:00" ;;
            *)               PTIME="00:30:00" ;;
        esac
    fi
    sed -e "s/XX_APPROACH/${APPROACH}/g" \
        -e "s/XX_METHOD/${METHOD}/g" \
        -e "s/XX_DATASET/${DS}/g" \
        -e "s/XX_SEED/${SEED}/g" \
        -e "s/XX_MODE/${MODE}/g" \
        -e "s/XX_MODALITY/both/g" \
        -e "s/XX_FILM/${FILM}/g" \
        -e "s/XX_TAG/${TAG}/g" \
        -e "s/XX_LORA_TAG/${LORA_TAG}/g" \
        -e "s/XX_ARCH_SUFFIX/${ARCH_SUFFIX}/g" \
        -e "s/XX_LL_SUFFIX/${LL_SUFFIX}/g" \
        -e "s/XX_ENC_SOURCE_APPROACH/${APPROACH}/g" \
        "$TEMPLATE" > "$TMP"
    sed -i "s|^#SBATCH --time=.*|#SBATCH --time=${PTIME}|" "$TMP"
    # Mechanism-ablation checkpoints live under approach<N>/ablation/, so every path
    # the probe builds has to be moved the same way launch_film_fixed.sh moves them:
    # TRAIN_OUT_DIR and ENC_SRC_DIR to FIND the checkpoint, PROBE_OUT_DIR to keep the
    # output beside it. Without this the probe silently looks in the reported-results
    # directory and either fails or -- worse -- probes the wrong arm.
    if [ -n "$ABLATION" ]; then
        sed -i -E "s#(Output/multibench/\\\$\{DATASET\}/approach\\\$\{(APPROACH|ENC_SOURCE_APPROACH)\})/#\1/ablation/#" "$TMP"
        sed -i -E "s#(Output/probe/multibench/\\\$\{DATASET\}/approach\\\$\{APPROACH\})/#\1/ablation/#" "$TMP"
    fi
    sbatch "$TMP"
    rm "$TMP"
}

_submit_branches() {
    local METHOD=$1 FILM=$2 TAG=$3 MODE=$4 DS=$5
    if [ "$APPROACH" = "4" -o "$APPROACH" = "5" ] && [ "$BRANCHES_FILTER" = "all" ]; then
        _submit "$METHOD" "$FILM" "$TAG" "$MODE" "$DS" curve
        _submit "$METHOD" "$FILM" "$TAG" "$MODE" "$DS" linear
    else
        _submit "$METHOD" "$FILM" "$TAG" "$MODE" "$DS" "$BRANCHES_FILTER"
    fi
}

DATASETS="$DATASET"
[ "$DATASET" = "all" ]    && DATASETS="mosi humor mustard"
[ "$DATASET" = "allnew" ] && DATASETS="mosei avmnist enrico"

for DS in $DATASETS; do
    # "fixed"/"matched" were missing here, so `--mode fixed --approach 4` matched no
    # MODE and submitted nothing at all. Those two modes are what makes a LoRA arm
    # comparable to the lambda-blind baselines (gmc/comm/factorcl), which are only
    # ever probed that way — without them there is no like-for-like table.
    for MODE in validation validation_cv fewshot fixed matched backbone; do
        [ "$MODE_FILTER" = "all" ] || [ "$MODE_FILTER" = "$MODE" ] || continue
        if [ "$APPROACH" = "3" ] || [ "$APPROACH" = "4" ]; then
            if [ "$ARCH" = "comm_based" ]; then
                # comm_based: proj only
                if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
                    _submit_branches simclr_single_per_batch proj base $MODE $DS
                fi
                if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
                    _submit_branches factorcl_warmup proj wv2_hlr5 $MODE $DS
                fi
            else
                if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
                    _submit_branches simclr_single_per_batch proj    base     $MODE $DS
                    _submit_branches simclr_single_per_batch token   base     $MODE $DS
                    _submit_branches simclr_single_per_batch full    base     $MODE $DS
                    _submit_branches simclr_single_per_batch simplex        base $MODE $DS
                    _submit_branches simclr_single_per_batch simplex4h      base $MODE $DS
                    _submit_branches simclr_single_per_batch simplex4h_norm base $MODE $DS
                    _submit_branches simclr_single_per_batch simplex6h      base $MODE $DS
                    _submit_branches simclr_single_per_batch duo_txt         base $MODE $DS
                fi
                if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
                    _submit_branches factorcl_warmup proj  wv2_hlr5 $MODE $DS
                    _submit_branches factorcl_warmup token wv2_hlr5 $MODE $DS
                    _submit_branches factorcl_warmup full  wv2_hlr5 $MODE $DS
                fi
            fi
        elif [ "$APPROACH" = "5" ]; then
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
                _submit_branches simclr_single_per_batch lora       base     $MODE $DS
                _submit_branches simclr_single_per_batch palora_enc base     $MODE $DS
                _submit_branches simclr_single_per_batch simplex    base     $MODE $DS
                _submit_branches simclr_single_per_batch simplex_enc_decomp_R base     $MODE $DS
                _submit_branches simclr_single_per_batch simplex_proj_decomp_R base     $MODE $DS
            fi
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
                _submit_branches factorcl_warmup lora wv2_hlr5 $MODE $DS
            fi
        else
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
                _submit simclr_single_per_batch none        base     $MODE $DS ""
                _submit simclr_single_per_batch token       base     $MODE $DS ""
                _submit simclr_single_per_batch full        base     $MODE $DS ""
                _submit simclr_single_per_batch palora_proj base     $MODE $DS ""
            fi
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl_warmup" ]; then
                _submit factorcl_warmup none  wv2_hlr5 $MODE $DS ""
                _submit factorcl_warmup token wv2_hlr5 $MODE $DS ""
                _submit factorcl_warmup full  wv2_hlr5 $MODE $DS ""
            fi
        fi
    done
    # gmc / comm / factorcl have no lambda sweep. They normally run mode=fixed, but
    # mode=backbone applies to them too -- that is the whole point of backbone, which
    # probes concat(enc_v, enc_t) identically for every method. So honour an explicit
    # --mode backbone here instead of forcing fixed.
    if [ "$APPROACH" = "2" ] || [ "$APPROACH" = "1" ]; then
        BASE_MODE="fixed"
        [ "$MODE_FILTER" = "backbone" ] && BASE_MODE="backbone"
        [ "$MODE_FILTER" = "all" ] || [ "$MODE_FILTER" = "fixed" ] \
            || [ "$MODE_FILTER" = "backbone" ] || continue
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "gmc" ]; then
            _submit gmc      none base $BASE_MODE $DS ""
        fi
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "comm" ]; then
            _submit comm     none base $BASE_MODE $DS ""
        fi
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
            _submit factorcl none base $BASE_MODE $DS ""
        fi
    fi
done
