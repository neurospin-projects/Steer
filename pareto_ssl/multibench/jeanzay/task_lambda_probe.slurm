#!/bin/bash
# High-precision task-vs-lambda probe on a GPU node.
#
# 5-fold CV x N probe seeds x AUC selection, then the blocked-permutation test on
# task-explained variance. Unlike probe.py this loads the checkpoints and
# recomputes z(lambda) itself, so --runs points at the TRAINING dirs.
#
# Cost: n_seeds x |grid| x n_tasks x (folds x probe_seeds x |LR_CS|) logistic fits.
# For the default mosei_multitask setup that is 5 x 15 x 5 x 75 = ~28k fits on top
# of 5 encoder passes, hence the 2h default. Lower PROBE_SEEDS if it is tight.
#
# Submit (defaults = mosei_multitask ap4 simplex, 5 folds, 5 probe seeds):
#     sbatch task_lambda_probe.slurm
#
# Override anything via the environment:
#     DATASET=mosei_multitask APPROACH=4 FILM=simplex PROBE_SEEDS=3 \
#         sbatch task_lambda_probe.slurm
#     RUNS="$SCRATCH/Output/multibench/mosei/approach5/*palora_enc*seed*" \
#         DATASET=mosei FILM=palora_enc APPROACH=5 sbatch task_lambda_probe.slurm
#SBATCH --job-name=task_lambda_probe
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/task_lambda_probe_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/task_lambda_probe_%j.err

set -e
set -x

module purge

DATASET="${DATASET:-mosei_multitask}"
APPROACH="${APPROACH:-4}"
FILM="${FILM:-simplex}"
FOLDS="${FOLDS:-5}"
PROBE_SEEDS="${PROBE_SEEDS:-5}"
READOUT="${READOUT:-amp}"
METRIC="${METRIC:-auc}"   # auc | balanced_acc | macro_f1 (selection AND reporting)
SCALER="${SCALER:-standard}"   # standard | center | none
WIDE_C="${WIDE_C:-0}"   # 1 = widened C grid (1e-3..1e4); reported results use 0
PCA_SHARED="${PCA_SHARED:-0}"      # 1 = one PCA basis per block (default: per-lambda)          # 1 = widened C grid (1 .. 1e6)
# decomp_R runs use enc_dim=40 / proj_dim=64, not the script defaults.
ENC_DIM="${ENC_DIM:-128}"
PROJ_DIM="${PROJ_DIM:-64}"
SPLIT="${SPLIT:-valid}"
# cv_valid = legacy (5-fold CV on $SPLIT). train = standard linear evaluation:
# the probe is FITTED on the train split and scored on $SPLIT / test.
PROBE_FIT="${PROBE_FIT:-cv_valid}"
N_PERM="${N_PERM:-20000}"
# Held-out protocol: pick lambda on $SPLIT, fit the probe there, score on test.
# TEST_ALL_LAM additionally scores EVERY grid preference on test, which is what
# lets consensus_test_table.py apply a fixed consensus lambda after the fact.
# BASELINE=1 probes a lambda-blind checkpoint (comm / gmc / factorcl) instead.
EXTRA=""
[ "${EVAL_TEST:-0}" = "1" ]    && EXTRA="$EXTRA --eval_test"
[ "${TEST_ALL_LAM:-0}" = "1" ] && EXTRA="$EXTRA --test_all_lam"
[ "${BASELINE:-0}" = "1" ]     && EXTRA="$EXTRA --baseline"

# Default: every LoRA-linear simplex training run for this dataset/approach.
# simplex requires the 2-branch (loralinear) head, so the glob is pinned to it.
RUNS="${RUNS:-$SCRATCH/Output/multibench/${DATASET}/approach${APPROACH}/*film${FILM}*loralinear*seed*}"
SUF=$([ "$SCALER" = "standard" ] || echo "_scaler${SCALER}")
# Keep protocols in separate files -- otherwise a train-fit run silently
# overwrites the reported cv_valid result.
[ "$PROBE_FIT" != "cv_valid" ] && SUF="${SUF}_pf${PROBE_FIT}"
[ "$READOUT" != "amp" ]        && SUF="${SUF}_ro${READOUT}"
OUT="${OUT:-$SCRATCH/Output/task_lambda_probe_${DATASET}_ap${APPROACH}_${FILM}${SUF}.json}"

mkdir -p "$SCRATCH/Output/logs" "$(dirname "$OUT")"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/pareto_ssl_multibench"

# Fail early and loudly if the glob matched nothing — otherwise the script just
# prints "No run dirs matched" and exits 0, which looks like a successful run.
n=$(ls -d $RUNS 2>/dev/null | wc -l)
echo "matched ${n} training run dir(s) for: $RUNS"
if [ "$n" -eq 0 ]; then
    echo "ERROR: no training run directories matched. Check DATASET/APPROACH/FILM."
    exit 1
fi
ls -d $RUNS

python pareto_ssl/multibench/task_lambda_probe.py \
    --runs        "$RUNS" \
    --dataset     "$DATASET" \
    --approach    "$APPROACH" \
    --film_mode   "$FILM" \
    --readout     "$READOUT" \
    --metric      "$METRIC" \
    --scaler      "$SCALER" \
    $([ "$WIDE_C" = "1" ] && echo --wide_c) \
    $([ "$PCA_SHARED" = "1" ] && echo --pca_shared) \
    --enc_dim     "$ENC_DIM" \
    --proj_dim    "$PROJ_DIM" \
    --split       "$SPLIT" \
    --probe_fit   "$PROBE_FIT" \
    --folds       "$FOLDS" \
    --probe_seeds "$PROBE_SEEDS" \
    --n_perm      "$N_PERM" \
    --device      cuda \
    --save_json   "$OUT" \
    $EXTRA

echo "--- done; results at $OUT"
