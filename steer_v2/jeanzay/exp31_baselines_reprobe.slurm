#!/bin/bash
# Exp31: re-probe the ORIGINAL ICLR baseline checkpoints on MultiBench (GMC, CoMM, FactorCL, CLIP, SimCLR) with EXACTLY the
# Exp31 protocol (V1 probe, --probe_fit train, --no_cka, validation-selected C, test at it). Read-only on the checkpoints;
# outputs go to icml_outputs/exp31_real_world/<date>_baseline_probes. Submitted with MODE=list first (prints what it found).
#   MODE=list   : print every baseline checkpoint dir found (no probing)
#   MODE=probe  array 0..N-1 : probe the N-th found dir
#SBATCH --job-name=v2_exp31_base
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs" OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
export MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz_${SLURM_JOB_ID}.json"   # per job: a shared file was read mid-rewrite by concurrent array tasks (2 consensus probes failed)
bash "$SCRATCH/icml_v2/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG"
cd "$STEER_V1_ROOT"
ROOT="${BASE_ROOT:-$SCRATCH/Output/multibench}"
mapfile -t DIRS < <(for ds in mosei mosei_multitask humor avmnist; do
  find "$ROOT/$ds" -maxdepth 3 -type f -name train_meta.json 2>/dev/null | xargs -r dirname | grep -E "/(gmc|comm|factorcl|clip|simclr_both)[_a-z]*_.*seed4[2-6]$" | grep -v "decomp_R\|simplex\|lora\|film(token|full)" ; done | sort)
case "$MODE" in
  list) echo "${#DIRS[@]} baseline checkpoints under $ROOT:"; printf '%s\n' "${DIRS[@]}" ;;
  probe)
    D="${DIRS[$SLURM_ARRAY_TASK_ID]}"; [ -n "$D" ] || { echo "no dir for index $SLURM_ARRAY_TASK_ID"; exit 0; }
    ds=$(echo "$D" | sed -E "s#^$ROOT/([^/]+)/.*#\1#"); ap=$(echo "$D" | grep -oE "approach[0-9]" | tr -dc 0-9); ap=${ap:-2}
    python pareto_ssl/multibench/probe.py --enc_dir "$D" --dataset "$ds" --approach "$ap" --mode validation --probe_fit train --no_cka \
      --out_dir "$STEER_V2_OUT/exp31_real_world/${EXP31_DATE}_baseline_probes/$ds/$(basename "$D")" ;;
  *) echo "MODE must be list|probe"; exit 1 ;;
esac
