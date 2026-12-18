#!/bin/bash
# STEER V2 Exp25 with 5 preferences per step (--prefs-per-step 5): the four arms B0 / A / Rh / Ra re-trained with 5 of the 15
# scheduled preferences sampled per step. Submitted by submit_exp25p5.sh.
#   MODE=train    array 0..11 : B0p5 (exp14, no mining) | Ap5 (exp24, mined everywhere) | Rhp5 (route u1ad_head) | Rap5 (route u1ad) x seeds 42-44
#   MODE=probe    array 0..47 : run i/4 at best | cwes | final | cwes on 9,600 labels (probe.py --exp exp25: encoder, heads, fused, adapters off)
#   MODE=summary  single      : gradient audit (Ap5, Rhp5, Rap5), pair identity (all), analyze_datascale --decisions exp25p5, information at the U1 vertex
#SBATCH --job-name=v2_exp25p5
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=05:00:00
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
O="$STEER_V2_OUT/exp25_gradient_routing"
COMMON=(--arm cond --schedule palora --placement all --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400 --prefs-per-step 5)
MINED=(--u1-loss mined --mine-mode full --nn-weight 1.0)
ARMS=(B0p5 Ap5 Rhp5 Rap5)
NAMES=(exp14_cond_d9600p5 exp24_cond_d9600fullp5 exp25_cond_d9600route_u1ad_head_p5 exp25_cond_d9600route_u1ad_p5)
RUNS=(); for i in 0 1 2 3; do for s in 42 43 44; do RUNS+=("$i $s"); done; done
W4=(best cwes final cwesX)
case "$MODE" in
  train)
    read -r I S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp25p5 ${ARMS[$I]} s$S on $(hostname)"
    case "${ARMS[$I]}" in
      B0p5) python $E/train.py --exp exp14 --variant d9600p5 "${COMMON[@]}" --seed "$S" ;;
      Ap5)  python $E/train.py --exp exp24 --variant d9600fullp5 "${COMMON[@]}" "${MINED[@]}" --seed "$S" ;;
      Rhp5) python $E/train.py --exp exp25 --variant d9600route_u1ad_head_p5 --route u1ad_head "${COMMON[@]}" "${MINED[@]}" --seed "$S" ;;
      Rap5) python $E/train.py --exp exp25 --variant d9600route_u1ad_p5 --route u1ad "${COMMON[@]}" "${MINED[@]}" --seed "$S" ;;
    esac ;;
  probe)
    read -r I S <<< "${RUNS[$((SLURM_ARRAY_TASK_ID / 4))]}"; W=${W4[$((SLURM_ARRAY_TASK_ID % 4))]}
    N="${NAMES[$I]}_s$S"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    if [ "$W" = cwesX ]; then python $E/probe.py --exp exp25 --ckpt "$CK/$N" --which cwes --probe-train expanded --date "$EXP25P5_DATE"
    else python $E/probe.py --exp exp25 --ckpt "$CK/$N" --which "$W" --date "$EXP25P5_DATE"; fi ;;
  summary)
    AUD=(); for i in 1 2 3; do for s in 42 43 44; do AUD+=("${NAMES[$i]}_s$s"); done; done
    python steer_v2/exp25_gradient_routing/audit_gradients.py --ckpts "$CK" --runs "${AUD[@]}" --which cwes --out "$O/${EXP25P5_DATE}_gradient_audit_p5"
    python $X/pair_identity.py --ckpts $(for i in 0 1 2 3; do for s in 42 43 44; do echo "$CK/${NAMES[$i]}_s$s"; done; done) \
      --which best cwes final --out "$O/${EXP25P5_DATE}_pair_identity_p5.json"
    python $X/analyze_datascale.py --decisions exp25p5 --root "$STEER_V2_OUT" --probes "$O/${EXP25P5_DATE}_probes" \
      --pairs "$O/${EXP25P5_DATE}_pair_identity_p5.json" --out "$O/${EXP25P5_DATE}_summary_p5"
    python steer_v2/exp22_mined_positives/info_analysis.py --ckpts "$CK" --which cwes --lam U1 \
      --models B0p5=${NAMES[0]} Ap5=${NAMES[1]} Rhp5=${NAMES[2]} Rap5=${NAMES[3]} --out "$O/${EXP25P5_DATE}_summary_p5/info_at_U1_vertex" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
