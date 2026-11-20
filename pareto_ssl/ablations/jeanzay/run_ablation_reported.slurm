#!/bin/bash
# MECHANISM ABLATION -- is the gain from the preference-conditioned LoRA WEIGHTS
# or from the preference-weighted LOSS?
#
# lambda enters STEER at exactly two places, and this varies them independently:
#   (A) the LoRA mix in the encoder   W(lambda) = W0 + (alpha/r) * sum_b lambda_b A_b B_b
#   (B) the loss weighting           L = lambda_R L_R + lambda_U1 L_U1 + lambda_U2 L_U2
#
#   ARM                 (A) weights   (B) loss      role
#   neither             off           uniform       null / read-out floor
#   loss_only           off           lambda-wtd    main effect of the objective alone
#   lora_only           on            uniform       main effect of the weights alone
#   full                on            lambda-wtd    reported STEER
#   unconditioned_lora  on, FROZEN    uniform       capacity control at matched params
#
# neither and loss_only are provably the SAME experiment (see
# PROOF_loss_weighting_collapses.md): a lambda-blind encoder with plain heads makes
# all three losses constant in lambda, so sum_lambda L collapses to |G| * L(centroid).
# Running both is the empirical demonstration of that collapse, and `neither` also
# calibrates the null -- the `dim` read-out slices different DIMENSIONS per lambda,
# so even a lambda-independent representation shows some spread. That residual is
# the floor every other arm must beat.
#
# EVERYTHING ELSE IS HELD FIXED across arms: data, epochs, lr, batch size, latent
# and proj dims, seeds, grid side, M, annealing schedule, lam_club, modality pair,
# read-out and probe protocol. Only --ablation changes.
#
# Results go to their own tree (pareto_ssl/results_ablation_mech/) so nothing
# previously reported is touched.
#
# Submit:  bash pareto_ssl/trifeature/jeanzay/launch_ablation.sh
#SBATCH --job-name=tf_ablm15
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH -A miu@h100
# %x = job name; #SBATCH is parsed before the script runs, so pass --job-name on
# the sbatch line to get ARM/SEED into the filename.
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/%x_%j.err

set -e
set -x
module purge
# The venv is built on a MODULE-provided interpreter (python 3.9.12, conda-forge),
# so `module purge` alone leaves bin/python unable to find its own site-packages
# and the first `import numpy` dies. Load the same module the venv was built from
# BEFORE activating. PYMODULE= (empty) skips the load for a venv on a system python.
# Default EMPTY: the python/3.9.12 module is broken on Jean-Zay (its hook sources
# a conda.sh under the deleted /gpfslocalsup) and the repaired venv does not need
# it -- bin/python3.9 now points at a live system 3.9. Set PYMODULE=<name> only if
# a future venv is rebuilt on a module interpreter.
PYMODULE=${PYMODULE-}
# `[ -n "$X" ] && cmd` would abort under set -e when X is empty: the failing test
# is the last command in the list, so the list's exit status is 1.
# Tolerant: a wrong/absent module name must not kill the job under set -e, since
# the venv may well work without it.
if [ -n "$PYMODULE" ]; then module load "$PYMODULE" || echo "WARNING: module load $PYMODULE failed, continuing"; fi

ABLATION=${ABLATION:-full}
SEED=${SEED:-42}
# The reported Trifeature arm: enc-site LoRA, CLUB weight 0.5, dim read-out.
# See memory project-prism-reported-arms -- Trifeature is lc05, NOT lc025.
METHOD=${METHOD:-simclr_simplex_enc_decomp_R}
LAM_CLUB=${LAM_CLUB:-0.5}
SIDE=${SIDE:-5}
# M=0 = ALL 15 preferences every step. THIS is the reported configuration:
# run_trifeature_corr.slurm:86 says so, benchmark.py:1352 reads
# `prefs_per_batch or len(simplex_prefs)`, and the reported corr00_*_lc05 runs have
# _m1/_m3/_m5 SIBLINGS, which only makes sense if the un-suffixed arm is M=15.
# The original run_ablation.slurm used 5 and its comment claimed that was the
# reported setting. It was not. That is the 2026-11-09 bug this file exists to fix.
PREFS_PER_BATCH=${PREFS_PER_BATCH:-0}
EPOCHS=${EPOCHS:-100}
READOUT=${READOUT:-dim}
PAIR=${PAIR:-M1,M2}

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
# tri15_corr00 is the set the benchmark actually reads: 2800 records x 3 modalities.
# NOT trifeatures_15shapes_corr00 (50000 records), which no template uses.
DATA_DIR="CoMM/data/tri15_corr00"
OUT_DIR="pareto_ssl/results_ablation_mech_m15/_parts/${ABLATION}_s${SEED}"

echo "=== ABLATION: $ABLATION  seed=$SEED  M=$PREFS_PER_BATCH  lam_club=$LAM_CLUB  readout=$READOUT -> $OUT_DIR ==="
mkdir -p "$SCRATCH/Output/logs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH_ROOT"

[ -f "$DATA_DIR/metadata.json" ] \
  || { echo "MISSING DATA: $DATA_DIR/metadata.json -- run sync_tri15_to_jeanzay.sh first"; exit 1; }
python - "$DATA_DIR" <<'PY'
import json, sys
r = json.load(open(sys.argv[1] + "/metadata.json"))
print(f"  {sys.argv[1]}: n={len(r)}  |R|={len({x['R'] for x in r})}  "
      f"corr_U2_with_R={r[0].get('corr_U2_with_R')}")
PY

mkdir -p "$OUT_DIR"
python pareto_ssl/benchmark.py \
    --data_dir "$DATA_DIR" \
    --out_dir  "$OUT_DIR" \
    --epochs $EPOCHS \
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
    --preference_schedule annealed \
    --annealing_temperature 1.0 \
    --lora_alpha 8 \
    --simplex_side $SIDE \
    --prefs_per_batch $PREFS_PER_BATCH \
    --anneal_mode power \
    --modality_pair "$PAIR" \
    --readout $READOUT \
    --lam_club $LAM_CLUB \
    --ablation $ABLATION

echo "ABLATION DONE -> $OUT_DIR"
