#!/bin/bash
# STEER V2 Experiment 44 (reliability-gated cross-modal CLUB on the frozen Exp27 STEER V2.0 checkpoint, seed 42, centroid), Trifeature only.
#   MODE=verify : verify44 (critic architecture / sign / gate on synthetic data) + 20-update dry runs of both arms on the REAL Exp27 weights
#   MODE=train  : ARM=control|club: 300 unique-head updates (blocks of 10, critic refresh after each block), TensorBoard at $O/tb/<arm>_s42
#   MODE=eval   : ARM=control|club: evalfast + mon42 on the snapshots (s000 = Exp27 reproduction, s030 / s090 / s150, final)
#SBATCH --job-name=v2_exp44
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%j.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; E44="$S/exp44_club_reliable"; E40="$S/exp40_fast_club"; E42="$S/exp42_factorcl"
O="$STEER_V2_OUT/exp44_club_reliable/${EXP44_DATE:?set EXP44_DATE}"; XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
mkdir -p "$O/tb" "$O/eval" "$O/eval_snap" "$O/mon42"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$MODE" in
  verify)
    (cd "$E44" && python verify44.py)
    for A in control club; do
      (cd "$E44" && python train44.py --arm $A --tag _verify --steps 20 --block 10 --ref-budget-init 3000 --main-budget-init 3000 --ref-budget 500 \
        --main-budget 500 --eval-every 10 --snap-steps 10 --fresh-every 1 --extra-train "$XD" --tb "$O/verify_tb/$A")
    done
    rm -rf "$STEER_V2_OUT/checkpoints/exp44_control_verify_s42" "$STEER_V2_OUT/checkpoints/exp44_club_verify_s42"
    echo "VERIFY44 JOB DONE" ;;
  train)
    (cd "$E44" && python train44.py --arm "${ARM:?}" --extra-train "$XD" --tb "$O/tb/${ARM}_s42") ;;
  eval)
    R=exp44_${ARM:?}_s42; CK="$STEER_V2_OUT/checkpoints/$R"
    if [ "$ARM" = control ]; then python "$E40/evalfast.py" --run $R --which s000 --out "$O/eval"; fi   # Exp27 reproduction (identical weights in both arms)
    python "$E40/evalfast.py" --run $R --which final --out "$O/eval"
    for w in s030 s090 s150; do
      if [ -f "$CK/${w}_proj_u1.pth" ]; then python "$E40/evalfast.py" --run $R --which $w --no-extra --out "$O/eval_snap"; fi
    done
    if [ "$ARM" = control ]; then python "$E42/mon42.py" --run $R --which s000 --out "$O/mon42"; fi
    if [ -f "$CK/s150_proj_u1.pth" ]; then python "$E42/mon42.py" --run $R --which s150 --out "$O/mon42"; fi
    python "$E42/mon42.py" --run $R --which final --out "$O/mon42"
    echo "EVAL DONE $R" ;;
  *) echo "MODE?"; exit 2 ;;
esac
