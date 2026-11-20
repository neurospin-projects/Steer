#!/bin/bash
#SBATCH --job-name=prism_neuro
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
# ^^^ reverted back from the temporary 06:00:00 (2026-09-23) -- that cut was
# only for the 2-day Jean Zay maintenance closure around 2026-09-13/14, which
# has long since passed. 20:00:00 is the original, confirmed-working value:
# had bumped this to 23:00:00 once to give the appended --grid extraction
# step more room, but that exceeded the QOS's max walltime
# (QOSMaxWallDurationPerJobLimit on submission). Training tops out ~14h for
# the slowest scope (full) at the default M=4 preferences/batch; a wider
# --num_prefs (M) multiplies per-step cost roughly linearly (each preference
# is a full separate LoRA-blended encoder forward, not a cheap head-only
# pass) -- M=15 (the full grid) is ~3.75x M=4's cost, so budget accordingly
# even at last_stage scope, which stayed under 6h at M=4 this session
# (job1976313=12656s, job1985301=12023s, job1992993=12502s) but likely won't
# at M=15. Extraction has been fast on Jean Zay's own storage, so 20h should
# still leave enough headroom. If it doesn't, split extraction into a
# separate follow-up job via extract_grid_jeanzay.slurm instead of raising
# this again -- check the QOS's actual max first (`sacctmgr show assoc
# user=$USER -p` or the exact number in the rejection message) rather than
# guessing upward.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A miu@h100
# ^^^ inferred from your code path (/lustre/fsn1/projects/rech/miu/ulq59dy is
# under the `miu` project) -- same project cmendoza's ALMA scripts use
# (miu@h100), just your own username (ulq59dy) instead of hers (ugf68us).
# Fix this if `miu` isn't actually your compute allocation for h100.

# ── Usage ──────────────────────────────────────────────────────────────────
#   sbatch launch_jeanzay.slurm <scope> [weight_decay] [grid_spacing] [rank_ratio] [beta_club] [alpha_alma] [rank_ratio_alma] [epochs] [proj_dim]
#   sbatch launch_jeanzay.slurm bottleneck                              # baseline (wd=0.01, spacing=4, rr=0.15, club=0.5, alpha_alma=2)
#   sbatch launch_jeanzay.slurm last_stage 0.05                          # stronger weight_decay pilot
#   sbatch launch_jeanzay.slurm full 0.01 3                              # coarser grid (10 pts) pilot
#   sbatch launch_jeanzay.slurm bottleneck 0.01 4 0.15 0.5 1            # alpha_alma=1, extra ALMA damping
#   sbatch launch_jeanzay.slurm last_stage 0.01 4 0.15 0.5 0.25 0.3     # rank_ratio_alma=0.3, ALMA-only extra capacity
#   sbatch launch_jeanzay.slurm last_stage 0.01 4 0.15 0.5 0.25 "" 20   # same as baseline but 20 epochs instead of 10
#   sbatch launch_jeanzay.slurm bottleneck 0.01 4 0.15 0.5 0.25 "" 10 256  # proj_dim=256 instead of the default 64
#   PRISM_NEURO_SIDE=left sbatch launch_jeanzay.slurm bottleneck        # left-side region instead of right
# scope is the only required arg -- mirrors "try all three regimes"; every other
# arg defaults to the existing baseline value so old-style 1-6 arg invocations
# behave exactly as before. alpha_champo stays fixed at 4 (not exposed) --
# the diagnosed collapse (cka_U_alma_vs_centroid drifting up over training,
# see memory project_prism_neuro_build) is ALMA-specific, so alpha_alma is
# the one being swept, not alpha_champo. rank_ratio_alma (7th arg, default
# empty) overrides ONLY ALMA's fractional rank -- train_prism_neuro.py has
# supported --rank_ratio_alma since the start, this script just never
# exposed it; pass "" to skip it and still set epochs (8th arg). proj_dim
# (9th arg, default 64) widens all four projection heads (R/U_champo/U_alma
# CLUB critic input) AND the "dim" readout's total_dim together -- these two
# MUST move together, since dim_readout()'s per-block slice silently caps at
# a block's own width and zero-pads the rest if total_dim > proj_dim
# (confirmed 2026-09-10: at total_dim=128 with 64-dim heads, a mixed lambda
# point that requests 96 dims from one block actually gets 64 real + 32
# zero-padding, no new information). Passing proj_dim here changes BOTH
# consistently (extract_embeddings.py's own total_dim already defaults to
# the checkpoint's own proj_dim, so nothing else needs to change downstream).
# 256 matches Champollion's own left-side bottleneck width (dim_c=256) so its
# projection head is no longer a bottleneck at all; ALMA (dim_a=512 on left)
# still compresses 2x into 256, vs 8x into 64 before. PRISM_NEURO_SIDE
# (left/right, default right) is an env var, not a positional arg, so every
# existing right-side invocation keeps working byte-for-byte unchanged --
# sbatch propagates the submitting shell's exported env into the job by
# default (--export=ALL).
# Output path: Output_prism_neuro/<side>/<scope>/<hyperparams that differ from
# baseline, e.g. club0.25/rr0.2/>/<date>_job<id>/ -- readable from the path
# alone, no args.json lookup needed, and always unique (train_prism_neuro.py's
# os.makedirs creates it, no mkdir needed beforehand) so relaunching never
# overwrites a previous run.

module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0
# ^^^ same module DeepLearning_Tracto's own ALMA training jobs use. It already
# provides nibabel/scipy/pandas/torchvision (verified: those jobs call the same
# preprocess.py/load_data.py this code reuses), so no extra pip install should
# be needed -- but if train_prism_neuro.py errors on a missing import, that's
# the first thing to check.

nvidia-smi
lscpu
free -h
set -x

# ── Paths ────────────────────────────────────────────────────────────────
# Code + training outputs: your own fsn1 project space (fast, your account).
# ALMA ckpt/crops + Champollion ckpt: your own fswork space too (the shared
# tgu/umy22uu Runs/ dir is write-restricted -- confirmed via mkdir Permission
# denied -- so these get rsynced under your own miu/ulq59dy fswork instead).
# Champollion CROPS stay read from the shared miu/commun path (read-only
# access there is fine; only writing under Runs/ was denied on the old
# tgu/umy22uu path this used to point at).
CODE_ROOT=/lustre/fsn1/projects/rech/miu/ulq59dy
DATA_ROOT=/lustre/fswork/projects/rech/miu/ulq59dy/prism_neuro
CHAMPO_SRC=/lustre/fswork/projects/rech/miu/commun/Input/UkBioBank40/crops/2mm/S.C.-sylv./mask

SIDE="${PRISM_NEURO_SIDE:-right}"
export PRISM_NEURO_SIDE="$SIDE"
# left/right ALMA checkpoints and crops are physically separate files staged
# under their own suffixed subdirs; right keeps the original un-suffixed
# names so nothing already staged there needs to move. Champollion's
# checkpoint is genuinely per-side too (different in_shape + trained
# weights), same treatment. Champollion crops live in ONE shared dir either
# way (both {L,R}skeleton.npy sit next to each other there) -- only the file
# prefix changes, so CHAMPO_SRC itself doesn't need a side subdir.
if [ "$SIDE" = "left" ]; then
  _PREFIX=L
  export PRISM_NEURO_CHAMPO_CKPT="$DATA_ROOT/champollion_ckpt_left/best_model_weights.pt"
  export PRISM_NEURO_ALMA_CKPT="$DATA_ROOT/alma_ckpt_left/ConvNet_final.ckpt"
  export PRISM_NEURO_ALMA_CROP_DIR="$DATA_ROOT/alma_crops_left/WholeBrain"
else
  _PREFIX=R
  export PRISM_NEURO_CHAMPO_CKPT="$DATA_ROOT/champollion_ckpt/best_model_weights.pt"
  export PRISM_NEURO_ALMA_CKPT="$DATA_ROOT/alma_ckpt/ConvNet_final.ckpt"
  export PRISM_NEURO_ALMA_CROP_DIR="$DATA_ROOT/alma_crops/WholeBrain"
fi
export PRISM_NEURO_CHAMPO_SUBJECT_CSV="$CHAMPO_SRC/${_PREFIX}skeleton_subject.csv"
# PRISM_NEURO_CHAMPO_NPY intentionally not set: defaults to
# {_PREFIX}skeleton.npy next to PRISM_NEURO_CHAMPO_SUBJECT_CSV -- correct
# here. Champollion crops load from this combined array, NOT individual files
# (Rcrops/ doesn't exist on Jean Zay for this region -- confirmed 2026-09-04).
# PRISM_NEURO_TRACTO_DIR intentionally not set: defaults to ../DeepLearning_Tracto
# relative to this script's own directory -- correct as long as prism_neuro/
# and DeepLearning_Tracto/ are synced as siblings under CODE_ROOT.

cd "$CODE_ROOT/prism_neuro"

SCOPE="${1:?usage: sbatch launch_jeanzay.slurm <bottleneck|last_stage|full> [weight_decay] [grid_spacing] [rank_ratio] [beta_club] [alpha_alma] [rank_ratio_alma] [epochs] [proj_dim] [head_hidden] [lr_schedule] [batch_size] [seed] [lr_champo] [lr_alma] [num_prefs]}"
WEIGHT_DECAY="${2:-0.01}"
GRID_SPACING="${3:-4}"
RANK_RATIO="${4:-0.15}"
BETA_CLUB="${5:-0.5}"
ALPHA_ALMA="${6:-2}"
RANK_RATIO_ALMA="${7:-}"  # empty = omit --rank_ratio_alma entirely, ALMA just uses RANK_RATIO like before
EPOCHS="${8:-10}"
PROJ_DIM="${9:-64}"  # widens all 4 heads + the "dim" readout's total_dim together -- see usage comment above
HEAD_HIDDEN="${10:-128}"  # each head's MLP is [encoder_dim, head_hidden, proj_dim] -- keep
LR_SCHEDULE="${11:-none}"  # "none" (default) or "cosine" -- see train_prism_neuro.py --lr_schedule help.
# Motivated by late-training oscillation (L_Ua/club_a never settling) seen on
# a 20-epoch last_stage/club1.0 run with the original flat lr=1e-3 throughout.
BATCH_SIZE="${12:-16}"  # was hardcoded to 16 everywhere until 2026-09-10; a
# larger batch could stabilize the CLUB critic's own MI estimate (the
# noisiest diagnostic all session, e.g. club_a oscillating late in training)
# and average out gradient noise across the sampled preferences per step.
SEED="${13:-42}"  # was hardcoded to train_prism_neuro.py's own --seed default
# (42) everywhere until 2026-09-10 -- every run this whole project has been a
# single seed, so no comparison so far has ever established what seed-to-seed
# noise even looks like on the downstream probes. Vary ONLY this to get that.
LR_CHAMPO="${14:-}"  # empty = omit --lr_champo entirely, both encoders use train_prism_neuro.py's
LR_ALMA="${15:-}"    # own --lr default (1e-3) for both, unchanged. See --lr_champo's own help
# text for why this lever (per-encoder LR) was never tried before 2026-09-13.
NUM_PREFS="${16:-4}"  # M -- how many of the 15-point grid's preferences get
# sampled and averaged into the loss per batch (train_prism_neuro.py's own
# --num_prefs, was hardcoded to 4 here and never exposed until 2026-09-23).
# M=15 would use the FULL grid every batch (matching the paper's own default,
# see train_prism_neuro.py's top-of-file docstring); this script's own
# hardcoded 4 was the design doc's cost-control default, not M=15 -- despite
# every run description this whole project referring to "15 preferences per
# batch", M has actually been 4 the entire time. Confirmed/corrected 2026-09-23.
# head_hidden >= proj_dim or you reintroduce a narrower bottleneck INSIDE the
# head (e.g. proj_dim=256 with the old head_hidden=128 default would make the
# head an hourglass, 256->128->256). Not enforced here, just don't do it.
RUN_DATE="$(date +%Y-%m-%d)"

# Hyperparameter-organized path: one segment per hyperparameter that differs
# from baseline (club=0.5, rr=0.15, alpha_alma=2, wd=0.01, gs=4), in a fixed
# order, so the directory path itself says what's in it -- no more opening
# args.json to find out. "base/" if nothing differs. Leaf is always
# <date>_job<SLURM_JOB_ID> for uniqueness: date/time alone (even to the
# second) let two same-scope jobs dispatched together collide on the
# identical directory (confirmed via real sacct data: 24 submitted jobs ->
# only 9 unique output directories, each collision silently interleaving/
# overwriting args.json, cka.csv, metrics.csv, AND the final checkpoint
# between whichever jobs collided). SLURM_JOB_ID is globally unique per job.
HP_SEGMENTS=()
[ "$BETA_CLUB" != "0.5" ] && HP_SEGMENTS+=("club${BETA_CLUB}")
[ "$RANK_RATIO" != "0.15" ] && HP_SEGMENTS+=("rr${RANK_RATIO}")
[ "$ALPHA_ALMA" != "2" ] && HP_SEGMENTS+=("alpha_alma${ALPHA_ALMA}")
[ -n "$RANK_RATIO_ALMA" ] && HP_SEGMENTS+=("rralma${RANK_RATIO_ALMA}")
[ "$WEIGHT_DECAY" != "0.01" ] && HP_SEGMENTS+=("wd${WEIGHT_DECAY}")
[ "$GRID_SPACING" != "4" ] && HP_SEGMENTS+=("gs${GRID_SPACING}")
[ "$EPOCHS" != "10" ] && HP_SEGMENTS+=("ep${EPOCHS}")
[ "$PROJ_DIM" != "64" ] && HP_SEGMENTS+=("projdim${PROJ_DIM}")
[ "$HEAD_HIDDEN" != "128" ] && HP_SEGMENTS+=("hh${HEAD_HIDDEN}")
[ "$LR_SCHEDULE" != "none" ] && HP_SEGMENTS+=("lrsched${LR_SCHEDULE}")
[ "$BATCH_SIZE" != "16" ] && HP_SEGMENTS+=("bs${BATCH_SIZE}")
[ "$SEED" != "42" ] && HP_SEGMENTS+=("seed${SEED}")
[ -n "$LR_CHAMPO" ] && HP_SEGMENTS+=("lrc${LR_CHAMPO}")
[ -n "$LR_ALMA" ] && HP_SEGMENTS+=("lra${LR_ALMA}")
[ "$NUM_PREFS" != "4" ] && HP_SEGMENTS+=("M${NUM_PREFS}")
if [ ${#HP_SEGMENTS[@]} -eq 0 ]; then
    HP_PATH="base"
else
    HP_PATH=$(IFS=/; echo "${HP_SEGMENTS[*]}")
fi
RUN_LEAF="${RUN_DATE}_job${SLURM_JOB_ID}"
# Right side keeps its original (no side segment) path -- it's the region
# every existing checkpoint/eval script already assumes; left gets its own
# top-level branch (sc_left) so the two regions' outputs never mix.
# SAVE_DIR_OVERRIDE (env var): bypass the HP-organized path entirely and save
# straight into a caller-chosen directory instead -- e.g. debug/instrumented
# runs (new grad_norm_Uc/grad_norm_Ua + tensorboard logging) that you want to
# find at one fixed, easy-to-probe path rather than buried under a dated job
# leaf. Still gets a $RUN_LEAF subdirectory appended, so re-running the same
# override twice doesn't overwrite the previous run.
if [ -n "${SAVE_DIR_OVERRIDE:-}" ]; then
  SAVE_DIR="$SAVE_DIR_OVERRIDE/$RUN_LEAF"
elif [ "$SIDE" = "left" ]; then
  SAVE_DIR="$CODE_ROOT/Output_prism_neuro/sc_left/$SCOPE/$HP_PATH/$RUN_LEAF"
else
  SAVE_DIR="$CODE_ROOT/Output_prism_neuro/$SCOPE/$HP_PATH/$RUN_LEAF"
fi

# 10 epochs by default, same for all three scopes (simplified back from a
# per-scope case block, 2026-09-04 -- see memory project_prism_neuro_build
# for the back-and-forth); overridable via the 8th positional arg. Costs per
# epoch still differ a lot (measured locally, batch_size=4: last_stage
# 0.245 s/step, full 0.553 s/step); at 10 epochs even the slowest scope
# (full) stays comfortably under the 20h walltime (~14h estimated) -- if you
# raise EPOCHS, check that estimate still clears 20h before submitting.

# alpha_champo=4 / alpha_alma=2 (not a shared --alpha 4): at rank_ratio=0.15,
# ALMA's narrower 128-d bottleneck gets rank 19 vs Champollion's 256-d -> rank
# 38, so the same alpha gives ALMA half the damping (scale=alpha/rank).
# alpha_alma=2 gives both encoders' Linear layers the same 0.105 scale.
# Confirmed needed from a real first Jean Zay run (2026-09-05): at shared
# alpha=4, Champollion's LoRA branch magnitude settled to a healthy ~0.3-1.0,
# but ALMA's kept climbing unbounded past 4x the base weight norm, and
# cka_U_alma_vs_centroid drifted back from ~0.3 toward ~0.7-0.8 over training
# -- the family collapsing back toward degenerate, not staying separated.
RANK_RATIO_ALMA_ARGS=()
[ -n "$RANK_RATIO_ALMA" ] && RANK_RATIO_ALMA_ARGS=(--rank_ratio_alma "$RANK_RATIO_ALMA")
# RESUME_FROM (env var, like PRISM_NEURO_SIDE): warm-start from an existing
# prism_neuro_final.pt instead of random init -- e.g. to add more epochs on
# top of an already-finished run. See train_prism_neuro.py --resume_from
# help for exactly what does/doesn't carry over (weights only, not optimizer
# state or the step counter). --scope/--rank*/--alpha*/etc above must match
# that checkpoint's own architecture or the weights won't load.
RESUME_ARGS=()
[ -n "${RESUME_FROM:-}" ] && RESUME_ARGS=(--resume_from "$RESUME_FROM")
LR_CHAMPO_ARGS=()
[ -n "$LR_CHAMPO" ] && LR_CHAMPO_ARGS=(--lr_champo "$LR_CHAMPO")
LR_ALMA_ARGS=()
[ -n "$LR_ALMA" ] && LR_ALMA_ARGS=(--lr_alma "$LR_ALMA")
python3 train_prism_neuro.py \
  --scope "$SCOPE" \
  --rank_ratio "$RANK_RATIO" \
  "${RANK_RATIO_ALMA_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  "${LR_CHAMPO_ARGS[@]}" \
  "${LR_ALMA_ARGS[@]}" \
  --alpha_champo 4 \
  --alpha_alma "$ALPHA_ALMA" \
  --weight_decay "$WEIGHT_DECAY" \
  --grid_spacing "$GRID_SPACING" \
  --beta_club "$BETA_CLUB" \
  --epochs "$EPOCHS" \
  --proj_dim "$PROJ_DIM" \
  --head_hidden "$HEAD_HIDDEN" \
  --lr_schedule "$LR_SCHEDULE" \
  --batch_size "$BATCH_SIZE" \
  --seed "$SEED" \
  --num_prefs "$NUM_PREFS" \
  --num_workers "$SLURM_CPUS_PER_TASK" \
  --device cuda \
  --save_dir "$SAVE_DIR"

# Grid embedding extraction (all 15 simplex points, full paired cohort) right
# after training, same job/GPU/env -- no more manual pull-then-extract-locally
# round trip. Idempotent-ish: extract_embeddings.py always overwrites, so a
# re-run of this exact save_dir (shouldn't happen, job-ID-stamped) would just
# redo it, not skip it.
# Skipped entirely for SIDE=left: the UKB-cohort grid isn't what left-side
# runs are evaluated on -- that's probe_external_tasks.py against ABCD/HCP
# instead (see prism_neuro's own probe_external_tasks.py), which extracts its
# own embeddings_{hcp,abcd}_grid on demand. Auto-extracting a UKB grid nobody
# uses just wasted GPU time and produced stray directories (confirmed
# 2026-09-08 -- 8 empty/unused embeddings_ukb_grid/ dirs under sc_left).
if [ "$SIDE" = "left" ]; then
  echo "[extract] side=left: skipping UKB-cohort grid extraction (not used for this region -- see probe_external_tasks.py)"
else
  echo "[extract] running --grid embedding extraction on the just-finished checkpoint"
  python3 extract_embeddings.py \
    --ckpt "$SAVE_DIR/prism_neuro_final.pt" \
    --out_dir "$SAVE_DIR/embeddings_ukb_grid" \
    --grid \
    --num_workers "$SLURM_CPUS_PER_TASK" \
    --device cuda
fi
