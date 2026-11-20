#!/bin/bash
# Verify that --ablation full is unchanged by the ablation patch.
#
# The ablation added a parameter to train_encoders and touched the loss line and
# the LoRA mix call sites. All of it is gated so `full` takes the original path --
# but "gated so it should be identical" is a claim, and this measures it.
#
# THREE 2-epoch runs at the same seed:
#   OLD   pre-ablation benchmark.py            (staged outside the repo tree)
#   NEW   patched benchmark.py, --ablation full
#   NEW2  patched benchmark.py again           -> cuDNN nondeterminism floor
# then compare every tensor in every checkpoint. old-vs-new must not exceed the
# new-vs-new floor; ideally both are exactly 0.
#
# Prerequisite (run from Neurospin, see the handoff):
#   rsync the pre-ablation benchmark.py + equiv_compare.py to $SCRATCH/equiv_check/
#
# Submit:  sbatch pareto_ssl/trifeature/jeanzay/equiv_check.slurm
#SBATCH --job-name=tf_equiv
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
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

SCRATCH_ROOT="$SCRATCH/pareto_ssl_multibench"
STAGE="$SCRATCH/equiv_check"
BASE="$SCRATCH/equiv_baseline"
SEED=42
EPOCHS=2
METHOD=simclr_simplex_enc_decomp_R
DATA_DIR="CoMM/data/tri15_corr00"

[ -f "$STAGE/benchmark_preablation.py" ] \
  || { echo "MISSING: $STAGE/benchmark_preablation.py -- rsync it from Neurospin first"; exit 1; }
[ -f "$STAGE/equiv_compare.py" ] \
  || { echo "MISSING: $STAGE/equiv_compare.py -- rsync it from Neurospin first"; exit 1; }

source "$SCRATCH/env_jeanzay/bin/activate"

# ── stage the baseline tree ───────────────────────────────────────────────────
# benchmark.py does sys.path.insert(parent.parent) and imports pareto_ssl.* from
# there, so the OLD file needs a complete pareto_ssl package beside it plus a CoMM
# sibling. Code only -- the 21 GB of results/ is irrelevant and must not be copied.
rm -rf "$BASE"
mkdir -p "$BASE"
rsync -a --include='*/' --include='*.py' --include='*.yaml' --exclude='*' \
    "$SCRATCH_ROOT/pareto_ssl/" "$BASE/pareto_ssl/"
ln -sfn "$SCRATCH_ROOT/CoMM" "$BASE/CoMM"
cp "$STAGE/benchmark_preablation.py" "$BASE/pareto_ssl/benchmark.py"

run_one () {   # $1 = tree root, $2 = out dir, $3.. = extra flags
    local root="$1"; local out="$2"; shift 2
    rm -rf "$out"; mkdir -p "$out"
    ( cd "$root" && python pareto_ssl/benchmark.py \
        --data_dir "$DATA_DIR" --out_dir "$out" \
        --epochs $EPOCHS --lr 0.0003 --batch_size 128 \
        --latent_dim 512 --proj_dim 256 --probe_shots 1 --device cuda \
        --methods $METHOD --encoder_param encoder \
        --dirichlet_alpha 0.3 --pareto_solver ls --seed $SEED \
        --preference_schedule annealed --annealing_temperature 1.0 \
        --lora_alpha 8 --simplex_side 5 --prefs_per_batch 5 \
        --anneal_mode power --modality_pair "M1,M2" \
        --readout dim --lam_club 0.5 "$@" )
}

OUT_OLD="$SCRATCH/equiv_out/old"
OUT_NEW="$SCRATCH/equiv_out/new"
OUT_NEW2="$SCRATCH/equiv_out/new2"

# OLD has no --ablation flag at all; passing one would be an argparse error.
run_one "$BASE"         "$OUT_OLD"
run_one "$SCRATCH_ROOT" "$OUT_NEW"  --ablation full
run_one "$SCRATCH_ROOT" "$OUT_NEW2" --ablation full

set +x
echo ""
echo "============================================================"
python "$STAGE/equiv_compare.py" "$OUT_OLD" "$OUT_NEW" "$OUT_NEW2"
echo "============================================================"
