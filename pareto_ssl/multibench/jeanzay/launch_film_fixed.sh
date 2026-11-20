#!/bin/bash
# Film mode comparison with best training config per method:
#   FactorCL : warmup_v2 + head_lr_mult=5  (wv2_hlr5)
#   SimCLR   : base config (uniform, hlr=1.0)
#
# Approach 1/2: film_mode in none|token|full  (4 static heads)
# Approach 3  : film_mode in proj|token|full  (DualFiLM heads)
# Approach 4  : film_mode in proj|token|full  (LoRA heads, curve or linear ablation)
#
# Usage: bash launch_film_fixed.sh [--flag value ...]
#   --dataset  : mosi | humor | mustard | mosei | mosei_multitask | chsims | avmnist | enrico | all | allnew
#                (default: humor;  all = mosi humor mustard;  allnew = mosei avmnist enrico)
#                mosei_multitask = the 7-label MOSEI build; SSL training is
#                label-free so it is identical to mosei here — the labels only
#                matter at probe time, where all 5 tasks are swept.
#   --approach : 1 | 2 | 3 | 4 | 5               (default: 2)
#   --seed     : int                              (default: 42)
#   --method   : simclr | factorcl | comm | clip | cross_self | all  (default: all)
#   --film     : none | token | full | proj | all (default: all)
#   --branches : curve | linear | all             (default: curve, approach 4/5 only)
#   --fix      : nofix | fix2 | ... | fix8 | fix9   (default: nofix)
#                fix9 = preference-ranking penalty. Forces a preference that
#                up-weights an objective to be genuinely BETTER at it, so the
#                15 preferences cannot all collapse to one representation
#                (measured adjacent-preference CKA is 0.94-0.97 without it).
#                Tune with --rank_penalty (beta) and --rank_margin.
#                fix8 = PaLoRA multi-preference annealed training; tune with
#                --num_preferences M (default 8) and --annealing_temperature Q (default 1.0)
#   --arch     : factorcl_based | comm_based      (default: factorcl_based)
#   --epochs   : int | auto                        (default: auto — per-dataset budget)
#   --time     : SLURM walltime, e.g. 20:00:00     (default: 8h; 20h for ap5 simplex)
#   --probe_mode : validation | validation_cv | fewshot | none  (default: validation)
#                The probe now runs in the SAME job right after training (like the
#                trifeature benchmark) — no separate probe launch needed.
#                Use --no_probe (or --probe_mode none) to train only.
#   --resume   : (flag) continue from <out_dir>/resume.pth (ap3/4/5); e.g. extend
#                a finished 100-epoch run: --epochs 200 --resume  (needs a resume.pth
#                written by a run launched with THIS code — older runs have none)
#
# NOTE: avmnist/mosei/enrico are only wired for approach 4/5 (LoRA) and the
# lambda-navigable methods; approaches 1/2 image encoders are not set up.
#
# Examples:
#   bash launch_film_fixed.sh --dataset humor --approach 2 --seed 42
#   bash launch_film_fixed.sh --dataset all --method comm --arch comm_based
#   bash launch_film_fixed.sh --dataset all --approach 4 --method simclr --film proj --branches curve
#   bash launch_film_fixed.sh --dataset all --approach 4 --method simclr --film proj --fix fix2
set -e

DATASET="humor"
APPROACH="2"
SEED="42"
METHOD_FILTER="all"
FILM_FILTER="all"
BRANCHES_FILTER="curve"
FIX_TAG="nofix"
ARCH="factorcl_based"
LORA_LAYERS="3"
LORA_RANK="4"
EPOCHS="auto"
TIME_OVERRIDE=""
RESUME=""
UNFREEZE=""        # ENRICO: fine-tune VGG features (--enrico_unfreeze)
PROBE_MODE="validation"   # probe runs in the SAME job after training; "none" to skip
NUM_PREF="5"       # Fix 8: M preferences per batch (used only when --fix fix8)
RANK_BETA="1.0"    # Fix 9: beta on the preference-ranking penalty
RANK_MARGIN="0.20" # Fix 9: required loss separation, in nats
ANNEAL_Q="1.0"     # Fix 8: PaLoRA annealing temperature Q
PROJ_DIM=""       # capacity sweep: head output dim (empty = trainer default 64)
CLIP_LOGIT_SCALE=""   # clip: learned temperature (real CLIP) instead of fixed
FACTORCL_OFFICIAL=""  # factorcl: reproduce the published setup exactly
LOSS_W=""             # baseline loss-term weights, e.g. "0.5,0.25,0.25"
CLUB_ITERS="1"        # factorcl CLUB-critic steps per batch (1 = official)
CRITIC_LR_MULT="1.0"  # factorcl CLUB-critic LR multiplier  (1.0 = official)
PREFS_PER_BATCH=0 # M target preferences per minibatch (0 = all 15, historical)
ANNEAL_MODE=power # power (historical) | linear (true centre-to-target)
LAM_CLUB=""       # simplex_enc_decomp_R: CLUB weight. 0 = readout-only ablation
# Mechanism ablation (decomp_R only): which of lambda's two entry points is live.
#   full (default) | lora_only | loss_only | neither
# Passed straight through to benchmark_multibench.py --ablation. Everything else
# on the command line is produced by the SAME code path as the reported runs, so
# the arms differ only in the mechanism -- that is the whole reason this goes here
# instead of into a hand-written slurm.
ABLATION=""
FUSION_HIDDEN=""  # gmc/comm only: MLP fusion-head width, to match the lambda-arms'
FUSION_OUT=""     #                evaluation-time head budget (empty = original Linear)
ENC_WIDTH=""      # capacity sweep: Transformer width, multiple of 10 (empty = 40)
LORA_ALPHA="8"     # Fix 8: PaLoRA α (scale = α/r = 8/4 = 2); "" → α=r (scale 1.0)
LORA_LR_MULT="10"  # adapter LR = lr * this. 10 is the trainer default, never swept.

while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)              RESUME="1";        shift 1 ;;
        --enrico_unfreeze)     UNFREEZE="1";      shift 1 ;;
        --no_probe)            PROBE_MODE="none"; shift 1 ;;
        --probe_mode)          PROBE_MODE="$2";   shift 2 ;;
        --num_preferences)     NUM_PREF="$2";     shift 2 ;;
        --annealing_temperature) ANNEAL_Q="$2";   shift 2 ;;
        --lora_alpha)          LORA_ALPHA="$2";   shift 2 ;;
        --proj_dim)            PROJ_DIM="$2";     shift 2 ;;
        --clip_logit_scale)    CLIP_LOGIT_SCALE="1";  shift 1 ;;
        --factorcl_official)   FACTORCL_OFFICIAL="1"; shift 1 ;;
        --loss_w)              LOSS_W="$2";          shift 2 ;;
        --club_iters)          CLUB_ITERS="$2";      shift 2 ;;
        --critic_lr_mult)      CRITIC_LR_MULT="$2";  shift 2 ;;
        --lam_club)            LAM_CLUB="$2";     shift 2 ;;
        --ablation)            ABLATION="$2";     shift 2 ;;
        --prefs_per_batch)     PREFS_PER_BATCH="$2"; shift 2 ;;
        --anneal_mode)         ANNEAL_MODE="$2";     shift 2 ;;
        --fusion_hidden)       FUSION_HIDDEN="$2"; shift 2 ;;
        --fusion_out)          FUSION_OUT="$2";    shift 2 ;;
        --enc_width)           ENC_WIDTH="$2";    shift 2 ;;
        --rank_penalty)        RANK_BETA="$2";    shift 2 ;;
        --rank_margin)         RANK_MARGIN="$2";  shift 2 ;;
        --dataset)      DATASET="$2";        shift 2 ;;
        --approach)     APPROACH="$2";       shift 2 ;;
        --seed)         SEED="$2";           shift 2 ;;
        --method)       METHOD_FILTER="$2";  shift 2 ;;
        --film)         FILM_FILTER="$2";    shift 2 ;;
        --branches)     BRANCHES_FILTER="$2"; shift 2 ;;
        --fix)          FIX_TAG="$2";        shift 2 ;;
        --arch)         ARCH="$2";           shift 2 ;;
        --lora_layers)  LORA_LAYERS="$2";    shift 2 ;;
        --lora_rank)    LORA_RANK="$2";      shift 2 ;;
        --lora_lr_mult) LORA_LR_MULT="$2";  shift 2 ;;
        --epochs)       EPOCHS="$2";         shift 2 ;;
        --time)         TIME_OVERRIDE="$2";  shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Per-dataset epoch budget (used when --epochs auto). Caps, not targets — watch
# loss/total for the plateau. avmnist has the most samples (fastest), enrico the
# fewest (needs many epochs).
_ds_epochs() {
    case "$1" in
        avmnist)          echo 100 ;;
        mosei)            echo 200 ;;
        mosei_multitask)  echo 200 ;;   # same features/size as mosei — same budget
        chsims)           echo 100 ;;   # 1368 train clips, MOSI-scale
        enrico)           echo 250 ;;
        *)                echo 100 ;;
    esac
}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE="$SCRIPT_DIR/template.slurm"

TIME="08:00:00"
if [ "$APPROACH" = "1" ]; then TIME="04:00:00"; fi
# simplex re-runs the heads (ap4) or the whole encoder (ap5) once PER PREFERENCE.
# With the default side-5 grid that is 15 forwards per batch — ~3x palora_enc — so
# the default 8h wall-clock would kill an ap5 simplex run around epoch 65 of 200.
if [ "$FILM_FILTER" = "simplex" ] && [ "$APPROACH" = "5" ]; then TIME="10:00:00"; fi
# simplex_enc_decomp_R: encoder rerun per preference + a CLUB critic step -> heavier than ap5 simplex
if [ "$FILM_FILTER" = "simplex_enc_decomp_R" ]; then TIME="10:00:00"; fi
# simplex_proj_decomp_R: same 4 heads + CLUB, but the encoder is lambda-blind and
# runs 4x per batch instead of 60x. Measured decomp_R at ~7h/200ep, so 8h is ample
# here; keep it explicit rather than relying on the default.
if [ "$FILM_FILTER" = "simplex_proj_decomp_R" ]; then TIME="08:00:00"; fi
# simplex_both_decomp_R: encoder rerun per preference (like the enc arm) AND LoRA heads
if [ "$FILM_FILTER" = "simplex_both_decomp_R" ]; then TIME="10:00:00"; fi
# Hard cap: Jean-Zay maintenance windows refuse jobs whose limit crosses the
# reservation ("ReqNodeNotAvail, Reserved for maintenance"). Every film mode is
# resumable from resume.pth (saved every 10% of epochs), so a capped run loses at
# most one checkpoint interval and can continue with --resume. --time still overrides.
_to_s() { local IFS=:; read -r h m s <<< "$1"; echo $((10#$h*3600 + 10#$m*60 + 10#${s:-0})); }
[ "$(_to_s "$TIME")" -gt 36000 ] && TIME="10:00:00"
[ -n "$TIME_OVERRIDE" ] && TIME="$TIME_OVERRIDE"

# Map human-readable branch name to numeric value for Python
_branches_num() {
    [ "$1" = "linear" ] && echo 2 || echo 3
}

# Map fix tag to lora_lr_mult_t value
_fix_lr_mult_t() {
    case "$1" in
        fix2|fix23) echo 0.1 ;;
        *)          echo 1.0 ;;
    esac
}

# Map fix tag to var_reg_weight value
_fix_var_reg() {
    case "$1" in
        fix1)     echo 1.0 ;;
        fix1soft) echo 0.1 ;;
        *)        echo 0.0 ;;
    esac
}

# Map fix tag to warmup_epochs value
_fix_warmup() {
    case "$1" in
        fix3|fix23|fix6|fix7) echo 30 ;;
        *)                    echo 0  ;;
    esac
}

# Map fix tag to curve_reg_weight value (approach 6)
_fix_curve_reg() {
    case "$1" in
        fix6) echo 5.0 ;;
        *)    echo 0.0 ;;
    esac
}

# Map fix tag to orth_reg_weight value (approach 7)
_fix_orth_reg() {
    case "$1" in
        fix7) echo 0.01 ;;
        *)    echo 0.0  ;;
    esac
}

# Map fix tag to --proj_prenorm flag (empty string or the flag itself)
_fix_prenorm() {
    case "$1" in
        prenorm) echo "--proj_prenorm" ;;
        *)       echo "" ;;
    esac
}

# ------------------------------------------------------------------ #
# SINGLE SOURCE OF TRUTH for the run suffix embedded in output paths. #
# Must match _run_suffix() in launch_probe_film_fixed.sh exactly.     #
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

N_SUBMITTED=0

_submit() {
    local METHOD="$1" FILM="$2" LAM_DIST="$3" HLR="$4" TAG="$5" DS="$6" BRANCHES="$7"
    [ "$FILM_FILTER" = "all" ] || [ "$FILM_FILTER" = "$FILM" ] || return 0
    N_SUBMITTED=$((N_SUBMITTED + 1))

    local LR_MULT_T VAR_REG WARMUP CURVE_REG ORTH_REG PRENORM_FLAG FIX_SUFFIX BRANCHES_NUM LR WD ARCH_SUFFIX
    LR_MULT_T=$(_fix_lr_mult_t "$FIX_TAG")
    VAR_REG=$(_fix_var_reg "$FIX_TAG")
    WARMUP=$(_fix_warmup "$FIX_TAG")
    CURVE_REG=$(_fix_curve_reg "$FIX_TAG")
    ORTH_REG=$(_fix_orth_reg "$FIX_TAG")
    PRENORM_FLAG=$(_fix_prenorm "$FIX_TAG")
    FIX_SUFFIX=$([ "$FIX_TAG" = "nofix" ] && echo "" || echo "_${FIX_TAG}")
    # capacity sweep writes to its own dir; without this every proj_dim would land
    # on the same OUT_DIR and silently overwrite the previous one
    [ -n "$PROJ_DIM" ] && FIX_SUFFIX="${FIX_SUFFIX}_pd${PROJ_DIM}"
    # diagnostic critic settings must not overwrite the official-setup runs
    [ -n "$CLIP_LOGIT_SCALE" ]     && FIX_SUFFIX="${FIX_SUFFIX}_ls"
    [ -n "$FACTORCL_OFFICIAL" ]    && FIX_SUFFIX="${FIX_SUFFIX}_official"
    [ -n "$LOSS_W" ] && FIX_SUFFIX="${FIX_SUFFIX}_lw$(echo "$LOSS_W" | tr -d "." | tr "," "-")"
    [ "$CLUB_ITERS" != "1" ]       && FIX_SUFFIX="${FIX_SUFFIX}_ci${CLUB_ITERS}"
    [ "$CRITIC_LR_MULT" != "1.0" ] && FIX_SUFFIX="${FIX_SUFFIX}_clr$(echo "$CRITIC_LR_MULT" | tr -d '.')"
    # lam_club in the dir name: the 0 and 1 ablations must not overwrite each other
    [ -n "$LAM_CLUB" ] && FIX_SUFFIX="${FIX_SUFFIX}_lc$(echo "$LAM_CLUB" | tr -d ".")"
    # The arm MUST appear in the run name or the four arms overwrite each other --
    # they share film_mode, dataset, seed and every hyperparameter by design. `full`
    # is suffixed too: without _ablfull it would take the EXACT name of the reported
    # run, and only the parent directory would tell them apart.
    [ -n "$ABLATION" ] && FIX_SUFFIX="${FIX_SUFFIX}_abl${ABLATION}"
    # M and the annealing mode must appear in the run name: an M sweep compared against
    # the all-15 runs would otherwise overwrite them
    [ "$PREFS_PER_BATCH" != "0" ] && FIX_SUFFIX="${FIX_SUFFIX}_m${PREFS_PER_BATCH}"
    [ "$ANNEAL_MODE" != "power" ] && FIX_SUFFIX="${FIX_SUFFIX}_ann${ANNEAL_MODE}"
    # distinct dir: a capacity-matched CoMM/GMC must NOT overwrite the original.
    [ -n "$FUSION_HIDDEN" ] && FIX_SUFFIX="${FIX_SUFFIX}_fh${FUSION_HIDDEN}"
    [ -n "$FUSION_OUT" ]    && FIX_SUFFIX="${FIX_SUFFIX}_fo${FUSION_OUT}"
    [ -n "$ENC_WIDTH" ] && FIX_SUFFIX="${FIX_SUFFIX}_ew${ENC_WIDTH}"
    [ "$LORA_RANK" != "4" ] && FIX_SUFFIX="${FIX_SUFFIX}_r${LORA_RANK}"
    [ "$LORA_LR_MULT" != "10" ] && FIX_SUFFIX="${FIX_SUFFIX}_lm$(echo "$LORA_LR_MULT" | tr -d ".")"
    # α must appear in the run name, otherwise an α sweep silently overwrites itself
    # (α only takes effect for fix8/annealed runs).
    if [ "$FIX_TAG" = "fix8" ] && [ -n "$LORA_ALPHA" ] && [ "$LORA_ALPHA" != "8" ]; then
        FIX_SUFFIX="${FIX_SUFFIX}_a${LORA_ALPHA}"
    fi
    # comm uses its own paper lr/wd; all others use config defaults
    if [ "$METHOD" = "comm" ]; then LR="1e-3"; WD="1e-2"; else LR="3e-4"; WD="1e-4"; fi
    # comm_based arch uses _cb suffix to keep results separate from factorcl_based
    ARCH_SUFFIX=$([ "$ARCH" = "comm_based" ] && echo "_cb" || echo "")

    if [ "$APPROACH" = "4" ] || [ "$APPROACH" = "5" ]; then
        BRANCHES_NUM=$(_branches_num "$BRANCHES")
    else
        BRANCHES_NUM=3
    fi

    local RUN_SUFFIX=$(_run_suffix "$BRANCHES" "$FIX_SUFFIX")
    local LL_SUFFIX=$([ "$LORA_LAYERS" = "3" ] && echo "" || echo "_ll${LORA_LAYERS}")
    local OUT_NAME="${METHOD}_film${FILM}${RUN_SUFFIX}_${TAG}_seed${SEED}${LL_SUFFIX}${ARCH_SUFFIX}"
    # Same path convention as launch_probe_film_fixed.sh (mode before _seed), so
    # summarize_results.py sees these exactly like separately-probed runs.
    local PROBE_NAME="${METHOD}_film${FILM}${RUN_SUFFIX}_${TAG}_${PROBE_MODE}_seed${SEED}${LL_SUFFIX}${ARCH_SUFFIX}"

    local TMP=$(mktemp /tmp/slurm_filmfix_XXXXXX.slurm)
    sed -e "s/XX_DATASET/$DS/g" \
        -e "s/XX_PROJ_DIM/${PROJ_DIM:-0}/g" \
        -e "s/XX_CLIP_LOGIT_SCALE/${CLIP_LOGIT_SCALE:-0}/g" \
        -e "s/XX_FACTORCL_OFFICIAL/${FACTORCL_OFFICIAL:-0}/g" \
        -e "s/XX_LOSS_W/${LOSS_W:-none}/g" \
        -e "s/XX_CLUB_ITERS/${CLUB_ITERS}/g" \
        -e "s/XX_CRITIC_LR_MULT/${CRITIC_LR_MULT}/g" \
        -e "s/XX_LAM_CLUB/${LAM_CLUB:--1}/g" \
        -e "s/XX_PREFS_PER_BATCH/${PREFS_PER_BATCH}/g" \
        -e "s/XX_ANNEAL_MODE/${ANNEAL_MODE}/g" \
        -e "s/XX_FUSION_HIDDEN/${FUSION_HIDDEN:-0}/g" \
        -e "s/XX_FUSION_OUT/${FUSION_OUT:-0}/g" \
        -e "s/XX_ENC_WIDTH/${ENC_WIDTH:-0}/g" \
        -e "s/XX_APPROACH/$APPROACH/g" \
        -e "s/XX_METHOD/$METHOD/g" \
        -e "s/XX_LAM_DIST/$LAM_DIST/g" \
        -e "s/XX_SEED/$SEED/g" \
        -e "s/XX_FILM/$FILM/g" \
        -e "s/XX_TAG/$TAG/g" \
        -e "s/XX_HEAD_LR_MULT/$HLR/g" \
        -e "s/XX_LORA_BRANCHES/$BRANCHES_NUM/g" \
        -e "s/XX_LORA_LR_MULT_T/$LR_MULT_T/g" \
        -e "s/XX_LORA_LAYERS/$LORA_LAYERS/g" \
        -e "s/XX_LORA_RANK/$LORA_RANK/g" \
        -e "s/XX_LORA_LR_MULT/$LORA_LR_MULT/g" \
        -e "s/XX_VAR_REG_WEIGHT/$VAR_REG/g" \
        -e "s/XX_CURVE_REG_WEIGHT/$CURVE_REG/g" \
        -e "s/XX_ORTH_REG_WEIGHT/$ORTH_REG/g" \
        -e "s/XX_PROJ_PRENORM/$PRENORM_FLAG/g" \
        -e "s/XX_WARMUP_EPOCHS/$WARMUP/g" \
        -e "s/XX_LR/$LR/g" \
        -e "s/XX_WD/$WD/g" \
        -e "s/XX_ARCH/$ARCH/g" \
        -e "s/XX_OUT_NAME/$OUT_NAME/g" \
        -e "s/XX_PROBE_MODE/$PROBE_MODE/g" \
        -e "s/XX_PROBE_NAME/$PROBE_NAME/g" \
        -e "s/XX_TIME/$TIME/g" \
        "$TEMPLATE" > "$TMP"

    # Override the template's hardcoded epoch count (100) with the chosen budget.
    local EP
    if [ "$EPOCHS" = "auto" ]; then EP=$(_ds_epochs "$DS"); else EP="$EPOCHS"; fi
    sed -i -E "s/--epochs[[:space:]]+[0-9]+/--epochs        $EP/" "$TMP"

    # Opt-in resume: append --resume to the training call (loads <out_dir>/resume.pth).
    [ -n "$RESUME" ] && sed -i -E "s#--device[[:space:]]+cuda#& --resume#" "$TMP"

    # ENRICO: fine-tune the VGG features instead of freezing.
    [ -n "$UNFREEZE" ] && sed -i -E "s#--device[[:space:]]+cuda#& --enrico_unfreeze#" "$TMP"

    # palora_proj (ap1/2): PaLoRA-style training of the four-head output mixture —
    # always multi-preference, so it needs the same preference flags as fix8.
    if [ "$FILM" = "palora_proj" ] || [ "$FILM" = "palora_enc" ] || [ "$FILM" = "simplex" ] \
       || [ "$FILM" = "simplex4h" ] || [ "$FILM" = "simplex4h_norm" ] || [ "$FILM" = "simplex6h" ] || [ "$FILM" = "duo_txt" ] \
       || [ "$FILM" = "simplex_enc_decomp_R" ] || [ "$FILM" = "simplex_proj_decomp_R" ] \
       || [ "$FILM" = "simplex_both_decomp_R" ]; then
        local PF="--preference_schedule annealed --num_preferences $NUM_PREF --annealing_temperature $ANNEAL_Q"
        { [ "$FILM" = "palora_enc" ] || [ "$FILM" = "simplex" ] || [ "$FILM" = "simplex_proj_decomp_R" ]; } && [ -n "$LORA_ALPHA" ] && PF="$PF --lora_alpha $LORA_ALPHA"
        case "$FILM" in simplex|simplex4h|simplex4h_norm|simplex6h|duo_txt|simplex_enc_decomp_R|simplex_proj_decomp_R|simplex_both_decomp_R)
            PF="$PF --simplex_side ${SIMPLEX_SIDE:-5}" ;; esac
        sed -i -E "s#--device[[:space:]]+cuda#& $PF#" "$TMP"
    fi

    # Mechanism ablation: append to the TRAINING call. The anchor matches the literal
    # "--device        cuda" of the training command only -- template.slurm's probe
    # call writes "--device    $DEV", so probe.py never sees --ablation (it would
    # abort on an unrecognised argument).
    if [ -n "$ABLATION" ]; then
        sed -i -E "0,/--device[[:space:]]+cuda/s##& --ablation $ABLATION#" "$TMP"
        # Mechanism-ablation runs live under their OWN approach-level subdirectory, so
        # no ablation job can write anywhere near the reported checkpoints -- not even
        # with a name collision, a bad --seed or a truncated FIX_SUFFIX. Belt and
        # braces alongside the _abl<arm> suffix above: the suffix keeps the four arms
        # apart, the directory keeps the whole study away from the paper's results.
        # Both the training OUT_DIR and the in-job PROBE_OUT_DIR are moved, so the
        # probe output stays beside the checkpoint it came from.
        sed -i -E "s#(Output/multibench/\\\$\{DATASET\}/approach\\\$\{APPROACH\})/#\1/ablation/#" "$TMP"
        sed -i -E "s#(Output/probe/multibench/\\\$\{DATASET\}/approach\\\$\{APPROACH\})/#\1/ablation/#" "$TMP"
    fi

    # Fix 9: preference-ranking penalty. Applies on top of whatever preference
    # machinery the film mode already set up (simplex / palora_*), so it is added
    # after that block rather than replacing it.
    if [ "$FIX_TAG" = "fix9" ]; then
        sed -i -E "s#--device[[:space:]]+cuda#& --rank_penalty $RANK_BETA --rank_margin $RANK_MARGIN#" "$TMP"
    fi

    # Fix 8: PaLoRA multi-preference annealed training (append the palora flags).
    if [ "$FIX_TAG" = "fix8" ]; then
        local PFLAGS="--preference_schedule annealed --num_preferences $NUM_PREF --annealing_temperature $ANNEAL_Q"
        [ -n "$LORA_ALPHA" ] && PFLAGS="$PFLAGS --lora_alpha $LORA_ALPHA"
        sed -i -E "s#--device[[:space:]]+cuda#& $PFLAGS#" "$TMP"
    fi

    sbatch "$TMP"
    rm "$TMP"
}

# Expand "all" branches into individual submissions (approaches 4 and 5)
_submit_branches() {
    local METHOD="$1" FILM="$2" LAM_DIST="$3" HLR="$4" TAG="$5" DS="$6"
    # The 3-branch "curve" head (LoRATriProjectionHead) is a 1-D lambda with a
    # curvature term and has no forward_mix, so it cannot represent a simplex
    # preference. BRANCHES_FILTER defaults to "curve", which silently produced jobs
    # that crashed mid-training; force linear for simplex instead.
    if { [ "$FILM" = "simplex" ] || [ "$FILM" = "simplex4h" ] || [ "$FILM" = "simplex4h_norm" ] \
         || [ "$FILM" = "simplex6h" ] || [ "$FILM" = "duo_txt" ] \
         || [ "$FILM" = "simplex_enc_decomp_R" ] || [ "$FILM" = "simplex_proj_decomp_R" ] \
         || [ "$FILM" = "simplex_both_decomp_R" ]; } \
         && [ "$BRANCHES_FILTER" != "linear" ]; then
        echo "  note: film=simplex requires 2 LoRA branches -> using --branches linear"
        _submit "$METHOD" "$FILM" "$LAM_DIST" "$HLR" "$TAG" "$DS" linear
        return 0
    fi
    if ([ "$APPROACH" = "4" ] || [ "$APPROACH" = "5" ]) && [ "$BRANCHES_FILTER" = "all" ]; then
        _submit "$METHOD" "$FILM" "$LAM_DIST" "$HLR" "$TAG" "$DS" curve
        _submit "$METHOD" "$FILM" "$LAM_DIST" "$HLR" "$TAG" "$DS" linear
    else
        _submit "$METHOD" "$FILM" "$LAM_DIST" "$HLR" "$TAG" "$DS" "$BRANCHES_FILTER"
    fi
}

DATASETS="$DATASET"
[ "$DATASET" = "all" ]    && DATASETS="mosi humor mustard"
[ "$DATASET" = "allnew" ] && DATASETS="mosei avmnist enrico"

for DS in $DATASETS; do
    if [ "$APPROACH" = "3" ] || [ "$APPROACH" = "4" ]; then
        if [ "$ARCH" = "comm_based" ]; then
            # comm_based: FusionTransformer is always λ-blind → proj only (token/full are no-ops)
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
                _submit_branches simclr_single_per_batch proj uniform 1.0 base $DS
            fi
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
                _submit_branches factorcl_warmup proj warmup_v2 5.0 wv2_hlr5 $DS
            fi
        else
            # factorcl_based: proj/token/full all distinct
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
                _submit_branches simclr_single_per_batch proj    uniform    1.0 base     $DS
                _submit_branches simclr_single_per_batch token   uniform    1.0 base     $DS
                _submit_branches simclr_single_per_batch full    uniform    1.0 base     $DS
                _submit_branches simclr_single_per_batch simplex        uniform 1.0 base $DS
                _submit_branches simclr_single_per_batch simplex4h      uniform 1.0 base $DS
                _submit_branches simclr_single_per_batch simplex4h_norm uniform 1.0 base $DS
                _submit_branches simclr_single_per_batch simplex6h      uniform 1.0 base $DS
                _submit_branches simclr_single_per_batch duo_txt         uniform 1.0 base $DS
            fi
            if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
                _submit_branches factorcl_warmup proj  warmup_v2 5.0 wv2_hlr5 $DS
                _submit_branches factorcl_warmup token warmup_v2 5.0 wv2_hlr5 $DS
                _submit_branches factorcl_warmup full  warmup_v2 5.0 wv2_hlr5 $DS
            fi
        fi
    elif [ "$APPROACH" = "5" ]; then
        # Approach 5: LoRA encoder + LoRA proj head (film_mode=lora)
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
            _submit_branches simclr_single_per_batch lora        uniform 1.0 base $DS
            _submit_branches simclr_single_per_batch palora_enc  uniform 1.0 base $DS
            _submit_branches simclr_single_per_batch simplex     uniform 1.0 base $DS
            _submit_branches simclr_single_per_batch simplex_enc_decomp_R uniform 1.0 base $DS
            _submit_branches simclr_single_per_batch simplex_proj_decomp_R uniform 1.0 base $DS
            _submit_branches simclr_single_per_batch simplex_both_decomp_R uniform 1.0 base $DS
        fi
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
            _submit_branches factorcl_warmup lora warmup_v2 5.0 wv2_hlr5 $DS
        fi
    else
        # Approaches 1/2: 4 static heads + gmc/comm joint baselines
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "simclr" ]; then
            _submit simclr_single_per_batch none        uniform 1.0 base     $DS 3
            _submit simclr_single_per_batch token       uniform 1.0 base     $DS 3
            _submit simclr_single_per_batch full        uniform 1.0 base     $DS 3
            _submit simclr_single_per_batch palora_proj uniform 1.0 base     $DS 3
        fi
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl_warmup" ]; then
            _submit factorcl_warmup none  warmup_v2 5.0 wv2_hlr5 $DS 3
            _submit factorcl_warmup token warmup_v2 5.0 wv2_hlr5 $DS 3
            _submit factorcl_warmup full  warmup_v2 5.0 wv2_hlr5 $DS 3
        fi
        # GMC and CoMM baselines (no lambda, joint encoder)
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "gmc" ]; then
            _submit gmc  none uniform 1.0 base $DS 3
        fi
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "comm" ]; then
            _submit comm none uniform 1.0 base $DS 3
        fi
        # Vanilla FactorCL (Liang et al., NeurIPS 2023): CondNCE, no CLUB
        # hlr=1.0: high hlr causes shared heads to outpace unique heads → CondNCE diverges (HUMOR)
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "factorcl" ]; then
            _submit factorcl none uniform 1.0 base $DS 3
        fi
        # CLIP (cross-modal InfoNCE only) and Cross+Self (+ unimodal InfoNCE per modality)
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "clip" ]; then
            _submit clip none uniform 1.0 base $DS 3
        fi
        if [ "$METHOD_FILTER" = "all" ] || [ "$METHOD_FILTER" = "cross_self" ]; then
            _submit cross_self none uniform 1.0 base $DS 3
        fi
    fi
done

# A --film / --method that matches nothing submitted ZERO jobs and said nothing, which is
# how "simplex_both_decomp_R" looked like a cluster problem rather than a missing entry
# in the enumeration above.
if [ "$N_SUBMITTED" -eq 0 ]; then
    echo "ERROR: no job matched --film '$FILM_FILTER' --method '$METHOD_FILTER' --approach $APPROACH" >&2
    echo "  approach 5 film modes: lora palora_enc simplex simplex_enc_decomp_R simplex_proj_decomp_R simplex_both_decomp_R" >&2
    exit 1
fi
echo "submitted $N_SUBMITTED job(s)"
