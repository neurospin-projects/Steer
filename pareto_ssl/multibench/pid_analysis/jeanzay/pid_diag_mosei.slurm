#!/bin/bash
#SBATCH --job-name=pid_diag_mosei
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_diag_mosei_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/Output/logs/pid_diag_mosei_%j.err
#
# Is PRISM's flat, ~90%-redundant MOSEI PID real, or an estimator artifact?
#
# MOSEI vision is at CHANCE for sentiment (vision-unique ~0.0004 bits at dataset level),
# so a sentiment prediction should decompose as mostly U_text with R small. We measured
# the opposite (R 0.83-0.97, U_text 0.03-0.17), which is backwards -- redundancy requires
# BOTH sources to carry the signal.
#
# Three one-preference runs separate the causes:
#   1. true label, flattened sources  -- the reference row. Mostly redundant here means
#      the estimator inflates R and no model row can be believed.
#   2. true label, POOLED sources     -- same question at ~300 dims instead of ~15000.
#      Text-dominated here but not in (1) => flattening was overfitting.
#   3. yhat, pooled sources           -- the model row under whichever setup (2) validates.
# --null-perms 1 everywhere: the finite-sample floor was 0.03-0.18 bits on Trifeature,
# comparable to the ENTIRE U_text range measured on MOSEI.
set -e
set -x
module purge
JZ_SCRATCH="/lustre/fsn1/projects/rech/miu/ulq59dy"
source "$JZ_SCRATCH/env_jeanzay/bin/activate"
cd "$JZ_SCRATCH/pareto_ssl_multibench"
mkdir -p "$JZ_SCRATCH/Output/model_pid" "$JZ_SCRATCH/Output/logs"

E="${ENC_DIR:-$JZ_SCRATCH/Output/multibench/mosei/approach5/simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_lc025_base_seed42}"
S="pareto_ssl/multibench/pid_analysis/run_model_pid_multibench.py"
O="$JZ_SCRATCH/Output/model_pid"

python $S --enc-dir "$E" --dataset mosei --out "$O/diag_true_flat.json"   --target true        --lambdas 0 --null-perms 1
python $S --enc-dir "$E" --dataset mosei --out "$O/diag_true_pooled.json" --target true --pool --lambdas 0 --null-perms 1
python $S --enc-dir "$E" --dataset mosei --out "$O/diag_yhat_pooled.json"               --pool --lambdas 0 --null-perms 1

echo "DIAG DONE -> $O/diag_{true_flat,true_pooled,yhat_pooled}.json"
