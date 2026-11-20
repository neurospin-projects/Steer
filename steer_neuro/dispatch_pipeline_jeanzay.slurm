#!/bin/bash
#SBATCH --job-name=prism_dispatch
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A miu@h100
# ^^^ This job does zero real compute -- it only calls `sbatch` ~36 times to
# submit the actual extraction/eval jobs, so gres=gpu:1 here is wasteful, but
# it matches the one confirmed-working account/partition (miu@h100) on this
# project. Switch to a genuinely CPU-only partition/account if you have one.
#
# CAVEAT (verify this before relying on it): some HPC systems don't allow a
# running job to call `sbatch` itself -- compute nodes can lack access to the
# SLURM controller that login nodes have. If this job fails immediately
# (sbatch not found / connection error in the .err log), this wrapper isn't
# usable and you should run the dispatcher directly on the login node
# instead: `python3 dispatch_pipeline_jeanzay.py` (does exactly the same
# thing, guaranteed to work, just isn't itself an `sbatch` call).

module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0

CODE_ROOT=/lustre/fsn1/projects/rech/miu/ulq59dy
cd "$CODE_ROOT/prism_neuro"

set -x
python3 dispatch_pipeline_jeanzay.py
