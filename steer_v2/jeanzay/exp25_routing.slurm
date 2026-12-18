#!/bin/bash
# STEER V2 Exp25: preference-specific gradient routing of the mined U1 term (Exp24 recipe). Submitted by submit_exp25.sh.
#   MODE=train    array 0..5  : route u1ad_head | u1ad  x  seeds 42-44
#   MODE=probe    array 0..29 : the 6 new runs at best | cwes | final | cwes on 9,600 labels (24) + re-probes with the Exp25
#                               protocol (individual heads) of A = exp24_cond_d9600full and B0 = exp14_cond_d9600 at cwes (6)
#   MODE=summary  single      : gradient audit + geometry (A, Rh, Ra), pair identity (Rh, Ra), analyze_datascale --decisions exp25,
#                               information lower bounds at the U1 vertex (B0, A, Rh, Ra)
#SBATCH --job-name=v2_exp25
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True    # the CLUB critic tiles ~7 GB blocks; avoid fragmentation OOM
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$SCRATCH/icml_v2"
E=steer_v2/exp08_steer_preference
X=steer_v2/exp14_datascale
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
CK="$STEER_V2_OUT/checkpoints"
O="$STEER_V2_OUT/exp25_gradient_routing"
RUNS=(); for r in u1ad_head u1ad; do for s in 42 43 44; do RUNS+=("$r $s"); done; done
PROBES=(); for r in "${RUNS[@]}"; do read -r RT S <<< "$r"; for w in best cwes final cwesX; do PROBES+=("exp25_cond_d9600route_${RT}_s$S $w"); done; done
for s in 42 43 44; do PROBES+=("exp24_cond_d9600full_s$s cwes" "exp14_cond_d9600_s$s cwes"); done
case "$MODE" in
  train)
    read -r RT S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    echo "train exp25 route $RT s$S on $(hostname)"
    python $E/train.py --exp exp25 --arm cond --schedule palora --placement all --epochs 200 --cwes --variant "d9600route_$RT" \
      --extra-train "$XD" --samples-per-epoch 2400 --u1-loss mined --mine-mode full --nn-weight 1.0 --route "$RT" --seed "$S" ;;
  probe)
    read -r N W <<< "${PROBES[$SLURM_ARRAY_TASK_ID]}"
    [ -f "$CK/$N/config.json" ] || { echo "SKIP: $N has no config.json"; exit 0; }
    if [ "$W" = cwesX ]; then python $E/probe.py --exp exp25 --ckpt "$CK/$N" --which cwes --probe-train expanded --date "$EXP25_DATE"
    else python $E/probe.py --exp exp25 --ckpt "$CK/$N" --which "$W" --date "$EXP25_DATE"; fi ;;
  summary)
    ALLR=(); for s in 42 43 44; do ALLR+=("exp24_cond_d9600full_s$s" "exp25_cond_d9600route_u1ad_head_s$s" "exp25_cond_d9600route_u1ad_s$s"); done
    python steer_v2/exp25_gradient_routing/audit_gradients.py --ckpts "$CK" --runs "${ALLR[@]}" --which cwes --out "$O/${EXP25_DATE}_gradient_audit"
    python $X/pair_identity.py --ckpts $(for r in u1ad_head u1ad; do for s in 42 43 44; do echo "$CK/exp25_cond_d9600route_${r}_s$s"; done; done) \
      --which best cwes final --out "$O/${EXP25_DATE}_pair_identity.json"
    python $X/analyze_datascale.py --decisions exp25 --root "$STEER_V2_OUT" --probes "$O/${EXP25_DATE}_probes" \
      --pairs "$STEER_V2_OUT/exp14_datascale/${EXP14_DATE}_pair_identity.json" "$STEER_V2_OUT/exp24_cond_mined_positives/${EXP24_DATE}_pair_identity.json" \
              "$O/${EXP25_DATE}_pair_identity.json" --out "$O/${EXP25_DATE}_summary"
    python steer_v2/exp22_mined_positives/info_analysis.py --ckpts "$CK" --which cwes --lam U1 \
      --models B0=exp14_cond_d9600 A=exp24_cond_d9600full Rh=exp25_cond_d9600route_u1ad_head Ra=exp25_cond_d9600route_u1ad --out "$O/${EXP25_DATE}_summary/info_at_U1_vertex" ;;
  *) echo "MODE must be train|probe|summary"; exit 1 ;;
esac
