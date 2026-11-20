#!/bin/bash
# H2 — does the frontier survive when uniqueness is CORRELATED with redundancy?
#
# The one experiment in this project that varies a SINGLE condition. Architecture,
# tasks, probe, grid, epochs and seeds are all held fixed; only corr(U, R) changes:
#     tri15_corr00 / 25 / 50 / 75    corr_U2_with_R = 0.00 / 0.25 / 0.50 / 0.75
#
# DEFERRED (2026-08-27): a |R|=|U|=10 variant is prepared but NOT in use. At |R|=10
# the design reduces to one sentence -- "with probability c set U2 = R, otherwise
# draw U2 uniformly" -- because g(R) becomes the identity and no compensating draw
# is needed, which is far easier to publish. Current results are |R|=15 and valid.
# To switch at write-up time:
#     python pareto_ssl/trifeature/generate_corr_variant.py --num_shapes 10 \
#         --corr <c> --n 2800 --out CoMM/data/tri10_corr<NN>
# then change DATA_DIR below to tri10_corr${CORR} and rerun the sweep.
# All four are |R|=|U|=10, 2800 records: the complete working set the benchmark
# reads. With |R|=|U| the design is ONE sentence -- 'with probability c set
# U2 = R, otherwise draw U2 uniformly' -- and U2's marginal is uniform at every
# c with no compensating draw needed. The earlier |R|=15 variant needed a
# modular map plus a compensating distribution to hold the marginal fixed;
# correct, but far harder to describe, and R was at CEILING (share=1.0000 in
# every run) so the extra classes bought nothing measurable.
# U1 is never correlated, so the prediction is one-sided: u2 span collapses with
# corr, u1 span survives.
#
# WHAT DECIDES IT: on corr00 the shared-base simplex has lambda* within-seed
# variance of EXACTLY 0.0000 across 5 seeds (between 0.4714). If corr50 destroys
# that -- within-variance rises, share span collapses -- H2 is confirmed and we
# have a dose-response account of why MOSEI fails. If corr50 looks the same,
# separability is not the binding condition and H1/H3 carry the whole explanation.
#
# NOTE: two correlation levels is a comparison, not yet a curve. If the effect is
# there, generate 0.25 / 0.75 with the same generator and fill it in.
#
# Submit:  for c in 00 25 50 75; do for s in 42 43 44 45 46; do \
#            CORR=$c SEED=$s sbatch run_trifeature_corr.slurm; done; done
#
# Colour-pair variant (R = shape, U1 = colour, U2 = texture), 5 seeds:
#   for s in 42 43 44 45 46; do PAIR=M3,M2 METHOD=simclr_simplex_enc_decomp_R \
#     LAM_CLUB=0.5 SEED=$s sbatch --job-name=tf_m3m2_s$s \
#     pareto_ssl/trifeature/jeanzay/run_trifeature_corr.slurm; done
#SBATCH --job-name=tf_corr
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH -A miu@h100
# %x = job name. #SBATCH is parsed BEFORE the script runs, so $CORR/$METHOD cannot
# appear here -- pass --job-name on the sbatch line and it lands in the filename.
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge

CORR=${CORR:-00}
SEED=${SEED:-42}
METHOD=${METHOD:-simclr_lora_simplex}
# simplex_enc_decomp_R only: CLUB weight. 0 = readout-only ablation, so it is a
# MEANINGFUL value -- do not treat 0 as "unset".
LAM_CLUB=${LAM_CLUB:--1}
SIDE=${SIDE:-5}
# Which two of the three rendered modalities to pair. M1 shape+deformation,
# M2 shape+texture, M3 shape+colour -- every record has all three, same shape R.
# "M3,M2" gives unique1 = colour (U3), unique2 = texture (U2). Results go to a
# SEPARATE tree so the M1/M2 runs already on disk are never touched.
PAIR=${PAIR:-M1,M2}
PAIR_TAG=$(echo "$PAIR" | tr -d ',')
# Per-modality augmentation, e.g. AUGMENT=M3:nocolor. The default SimCLR recipe applies
# ColorJitter p=0.8 + RandomGrayscale p=0.2, so a COLOUR-unique head is trained to discard
# colour: measured U1 0.782 bits with a 2.333-bit shape leak, vs 1.111/1.448 for the
# deformation pair. Runs with an override go to their own tree so the two are comparable
# side by side rather than one overwriting the other.
AUGMENT=${AUGMENT:-}
AUG_TAG=$(echo "$AUGMENT" | tr -d ',:' | tr '[:upper:]' '[:lower:]')
Q=${Q:-1.0}
ALPHA=${ALPHA:-8}
# M preferences per minibatch (PaLoRA-style balanced cycle). 0 = every preference
# every step, which is the REPORTED configuration (M=15 on the side-5 grid) -- so
# M=15 needs no run of its own, the existing corr00_*_lc05 results already are it.
# Any other M writes to its own OUT_DIR suffix so nothing on disk is touched.
PREFS_PER_BATCH=${PREFS_PER_BATCH:-0}
ANNEAL_MODE=${ANNEAL_MODE:-power}

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
DATA_DIR="CoMM/data/tri15_corr${CORR}"
# OUT_DIR carries corr, method AND seed. A hardcoded OUT_DIR previously caused
# three jobs to overwrite a completed result; never reintroduce one.
# OUT_TAG lets several methods share one output dir. Needed because
# pareto_config.yaml maps checkpoint_alias: factorcl -> factorcl_heads, i.e. plain
# `factorcl` is a probe-only readout of factorcl_heads' checkpoints and has no
# training branch. Run METHOD="factorcl_heads factorcl" OUT_TAG=factorcl_heads to
# train once and probe both readouts; running METHOD=factorcl alone fails with
# FileNotFoundError on <out_dir>/factorcl_heads/enc_0.pth.
OUT_TAG=${OUT_TAG:-$METHOD}
# SCHED=single drops "--preference_schedule annealed". Needed for the lambda-BLIND
# baselines: benchmark.py:3056 appends "_fix8" to result_key under the annealed
# schedule, so checkpoints land in <method>_fix8/ while checkpoint_alias
# (factorcl -> factorcl_heads) resolves to the UN-suffixed <method>/ -- the plain
# factorcl probe then dies on FileNotFoundError. The flag is inert to the baseline
# training branches themselves, so removing it changes only the naming.
SCHED=${SCHED:-annealed}
OUT_ROOT="pareto_ssl/results_corr_sweep"
[ "$PAIR_TAG" != "M1M2" ] && OUT_ROOT="pareto_ssl/results_${PAIR_TAG}"
[ -n "$AUG_TAG" ] && OUT_ROOT="${OUT_ROOT}_${AUG_TAG}"
OUT_DIR="$OUT_ROOT/_parts/corr${CORR}_${OUT_TAG}_s${SEED}"
# the lc0 and lc1 ablations must not overwrite each other
[ "$LAM_CLUB" != "-1" ] && OUT_DIR="${OUT_DIR}_lc$(echo "$LAM_CLUB" | tr -d ".")"
# M-preference sweep: separate dir per M, and per annealing mode.
[ "$PREFS_PER_BATCH" != "0" ] && OUT_DIR="${OUT_DIR}_m${PREFS_PER_BATCH}"
[ "$ANNEAL_MODE" != "power" ] && OUT_DIR="${OUT_DIR}_ann${ANNEAL_MODE}"

echo "=== RUN: corr=$CORR method=$METHOD seed=$SEED lam_club=$LAM_CLUB pair=$PAIR augment=${AUGMENT:-default} M=$PREFS_PER_BATCH anneal=$ANNEAL_MODE -> $OUT_DIR ==="
mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

[ -f "$DATA_DIR/metadata.json" ] \
  || { echo "MISSING DATA: $DATA_DIR/metadata.json — rsync the subset first"; exit 1; }
python - "$DATA_DIR" <<'PY'
import json, sys
r = json.load(open(sys.argv[1] + "/metadata.json"))
print(f"  {sys.argv[1]}: n={len(r)}  |R|={len({x['R'] for x in r})}  "
      f"corr_U2_with_R={r[0].get('corr_U2_with_R')}")
PY

LC_FLAG=""
[ "$LAM_CLUB" != "-1" ] && LC_FLAG="--lam_club $LAM_CLUB"
mkdir -p "$OUT_DIR"
python pareto_ssl/benchmark.py \
    --data_dir "$DATA_DIR" \
    --out_dir  "$OUT_DIR" \
    --epochs 100 \
    --lr 0.0003 \
    --batch_size 128 \
    --latent_dim 512 \
    --proj_dim 256 \
    --probe_shots 1 \
    --device cuda \
    --methods $METHOD \
    --encoder_param encoder \
    --dirichlet_alpha 0.3 \
    --pareto_solver ls \
    --seed $SEED \
    --preference_schedule $SCHED \
    --annealing_temperature $Q \
    --lora_alpha $ALPHA \
    --simplex_side $SIDE \
    --prefs_per_batch $PREFS_PER_BATCH \
    --anneal_mode $ANNEAL_MODE \
    --modality_pair "$PAIR" \
    ${AUGMENT:+--augment "$AUGMENT"} \
    $LC_FLAG

echo "CORR SWEEP DONE -> $OUT_DIR"
