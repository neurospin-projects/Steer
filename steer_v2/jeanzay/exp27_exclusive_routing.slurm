#!/bin/bash
# STEER V2 Exp27: 2 x 2 exclusive objective-specific adapter routing x U1 mining with the UNIFIED one-softmax U1 objective.
# New arms: B (exclusive, no mining), C (unified mining, unrestricted), D (unified mining, exclusive); A = exp14_cond_d9600
# reused (identical recipe; per-preference accumulation verified equal to the joint graph); references C2t = exp24 (two-term
# mining) and Rh = Exp25. Submitted by submit_exp27.sh.
#   MODE=train    array 0..8  : B | C | D x seeds 42-44 (15 preferences per step, per-preference accumulation, one optimiser step)
#   MODE=probe    array 0..35 : run i/4 at best | cwes | final | cwes on 9,600 labels (probe.py --exp exp27 = Exp25 protocol)
#   MODE=summary  single      : pair identity (B, D), analyze_datascale --decisions exp27, adapter gradient-specialisation audit
#                               (A, B, C, D, C2t, Rh), information lower bounds at the U1 / R vertices and the centroid
#SBATCH --job-name=v2_exp27
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
E=steer_v2/exp08_steer_preference
X=steer_v2/exp14_datascale
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp27_exclusive_routing"
COMMON=(--exp exp27 --arm cond --schedule palora --placement all --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400)
UNI=(--u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified)
NAMES=(exp27_cond_d9600excl exp27_cond_d9600unifull exp27_cond_d9600unifullexcl)
RUNS=(); for i in 0 1 2; do for s in 42 43 44; do RUNS+=("$i $s"); done; done
W4=(best cwes final cwesX)
case "$MODE" in
  train)
    read -r I S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp27 ${NAMES[$I]} s$S on $(hostname)"
    case "$I" in
      0) python $E/train.py "${COMMON[@]}" --variant d9600excl --routing exclusive --seed "$S" ;;
      1) python $E/train.py "${COMMON[@]}" --variant d9600unifull --routing none "${UNI[@]}" --seed "$S" ;;
      2) python $E/train.py "${COMMON[@]}" --variant d9600unifullexcl --routing exclusive "${UNI[@]}" --seed "$S" ;;
    esac ;;
  probe)
    read -r I S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 4))]}"; W=${W4[$((SLURM_ARRAY_TASK_ID % 4))]}
    N="${NAMES[$I]}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    if [ "$W" = cwesX ]; then python $E/probe.py --exp exp27 --ckpt "$CK/$N" --which cwes --probe-train expanded --date "$EXP27_DATE"
    else python $E/probe.py --exp exp27 --ckpt "$CK/$N" --which "$W" --date "$EXP27_DATE"; fi ;;
  summary)
    python $X/pair_identity.py --ckpts $(for i in 0 1 2; do for s in 42 43 44; do echo "$CK/${NAMES[$i]}_s$s"; done; done) --which best cwes final \
      --out "$O/${EXP27_DATE}_pair_identity.json"
    python $X/analyze_datascale.py --decisions exp27 --root "$STEER_V2_OUT" --probes "$STEER_V2_OUT/exp25_gradient_routing/${EXP25_DATE}_probes" "$O/${EXP27_DATE}_probes" \
      --pairs "$STEER_V2_OUT/exp14_datascale/${EXP14_DATE}_pair_identity.json" "$STEER_V2_OUT/exp24_cond_mined_positives/${EXP24_DATE}_pair_identity.json" \
              "$STEER_V2_OUT/exp25_gradient_routing/${EXP25_DATE}_pair_identity.json" "$O/${EXP27_DATE}_pair_identity.json" --out "$O/${EXP27_DATE}_summary"
    SPEC=(); for s in 42 43 44; do SPEC+=("exp14_cond_d9600_s$s" "exp27_cond_d9600excl_s$s" "exp27_cond_d9600unifull_s$s" "exp27_cond_d9600unifullexcl_s$s" "exp24_cond_d9600full_s$s" "exp25_cond_d9600route_u1ad_head_s$s"); done
    python steer_v2/exp27_exclusive_routing/audit_specialisation.py --ckpts "$CK" --runs "${SPEC[@]}" --out "$O/${EXP27_DATE}_summary/specialisation"
    for LAMV in U1 R C; do
      python steer_v2/exp22_mined_positives/info_analysis.py --ckpts "$CK" --which cwes --lam "$LAMV" \
        --models A=exp14_cond_d9600 B=exp27_cond_d9600excl C=exp27_cond_d9600unifull D=exp27_cond_d9600unifullexcl C2t=exp24_cond_d9600full Rh=exp25_cond_d9600route_u1ad_head \
        --out "$O/${EXP27_DATE}_summary/info_at_${LAMV}"
    done ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
