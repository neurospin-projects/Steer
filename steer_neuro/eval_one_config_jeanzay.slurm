#!/bin/bash
#SBATCH --job-name=prism_eval1
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A miu@h100
# ^^^ NO CPU-only account exists on this project (confirmed via `sacctmgr
# show associations` -- only miu/tgu @{a100,h100,v100}, all GPU), so this is
# back on GPU like everything else. eval_downstream.py still never touches
# it, but that's unavoidable here -- what IS avoidable is the earlier
# queueing problem: --qos=qos_gpu_h100-dev routes this through the
# fast-turnaround dev queue instead of the standard qos_gpu_h100-t3 queue
# these jobs would otherwise share with multi-hour training runs. Dev QOS
# walltime caps are typically short (commonly ~2h on IDRIS clusters) -- these
# jobs finish in well under 30 min, but verify the cap isn't lower
# (`sacctmgr show qos qos_gpu_h100-dev` or similar) if this gets rejected.
# cpus-per-task stays at 8 (not the usual 24): each job's own workload
# doesn't need that many threads, and fewer per job means more of these
# small jobs can pack onto a shared node without oversubscribing it.

module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
# ^^^ pin numerical-library threading to the actual per-job CPU allocation
# (matches --cpus-per-task above) -- without this, numpy/sklearn/statsmodels
# via MKL can try to use the NODE's full core count rather than this job's
# cgroup-limited share, causing exactly the thread-oversubscription slowdown
# already seen locally when two such jobs ran on the same machine at once.

CODE_ROOT=/lustre/fsn1/projects/rech/miu/ulq59dy
DATA_ROOT=/lustre/fswork/projects/rech/miu/ulq59dy/prism_neuro
CHAMPO_SRC=/lustre/fswork/projects/rech/miu/commun/Input/UkBioBank40/crops/2mm/S.C.-sylv./mask

export PRISM_NEURO_CHAMPO_CKPT="$DATA_ROOT/champollion_ckpt/best_model_weights.pt"
export PRISM_NEURO_CHAMPO_SUBJECT_CSV="$CHAMPO_SRC/Rskeleton_subject.csv"
export PRISM_NEURO_ALMA_CKPT="$DATA_ROOT/alma_ckpt/ConvNet_final.ckpt"
export PRISM_NEURO_ALMA_CROP_DIR="$DATA_ROOT/alma_crops/WholeBrain"
# ^^^ same block as extract_grid_jeanzay.slurm/launch_jeanzay.slurm --
# eval_downstream.py's --label interruption path calls paired_dataset.py's
# champo_subjects(), which needs PRISM_NEURO_CHAMPO_SUBJECT_CSV or it falls
# back to a neurospin-only default path that doesn't exist on Jean Zay.

export PRISM_NEURO_HAND_FILE="$CODE_ROOT/prism_neuro/data/labels/handedness.csv"
export PRISM_NEURO_INTERRUPTED_SC_FILE="$CODE_ROOT/prism_neuro/data/labels/subjects_interrupted.csv"
export PRISM_NEURO_ALMA_RES_CSV="$CODE_ROOT/prism_neuro/data/alma_baseline.csv"
# ^^^ eval_downstream.py's own label/ALMA-baseline defaults are ALSO
# neurospin-only paths -- these need copies rsynced to Jean Zay first (see
# jeanzay/sync_to_jeanzay.sh's usage notes), same reasoning as above.

export PYTHONUSERBASE="$CODE_ROOT/python_user_base"
# ^^^ statsmodels (only thing eval_downstream.py needs beyond the module)
# isn't in the pytorch-gpu module and $HOME's pip --user quota is too small
# -- installed here instead (pip install --user with the same
# PYTHONUSERBASE exported), so it needs exporting here too for Python to
# find it at import time.
cd "$CODE_ROOT/prism_neuro"

# Usage: sbatch eval_one_config_jeanzay.slurm <label> <config_name> <dir|csv> <path> <out_csv>
LABEL="${1:?usage: sbatch eval_one_config_jeanzay.slurm <label> <config_name> <dir|csv> <path> <out_csv>}"
NAME="${2:?missing config_name}"
KIND="${3:?missing kind: dir|csv}"
SRC_PATH="${4:?missing path}"
OUT_CSV="${5:?missing out_csv}"

mkdir -p "$(dirname "$OUT_CSV")"

set -x
if [ "$KIND" = "csv" ]; then
    python3 eval_downstream.py --label "$LABEL" --no_default_alma_baseline --csv "${NAME}=${SRC_PATH}" --out_csv "$OUT_CSV"
else
    python3 eval_downstream.py --label "$LABEL" --no_default_alma_baseline --prism_dir "${NAME}=${SRC_PATH}" --out_csv "$OUT_CSV"
fi
