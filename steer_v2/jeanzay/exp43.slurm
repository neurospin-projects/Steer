#!/bin/bash
# STEER V2 Experiment 43 (shared / unique disentanglement before steering), Trifeature only, seed 42 pilot.
#   MODE=verify : verify43 (estimator, Stage A hook bit-identity + routing, Stage B freezing / matched arms); prints VERIFY43 PASS
#   MODE=stageA : fixed-centroid STEER (exp29 recipe, CLUB off, exclusive routing), 200 epochs, TensorBoard at $O/tb/stageA_s42
#   MODE=evalA  : evalfast (full) + mon42 on the Stage A final weights
#   MODE=stageB : ARM=control|hsic: Stage B from the Stage A final weights, then its own evaluation (final + 0/10/30/50 % snapshots)
#SBATCH --job-name=v2_exp43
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
S="$SCRATCH/icml_v2/steer_v2"; E43="$S/exp43_disentangle"; E40="$S/exp40_fast_club"; E42="$S/exp42_factorcl"; E08="$S/exp08_steer_preference"
O="$STEER_V2_OUT/exp43_disentangle/${EXP43_DATE:?set EXP43_DATE}"; XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
A=exp29_fixed_exp43A_C_s42; mkdir -p "$O/tb" "$O/eval" "$O/eval_snap" "$O/mon42"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$MODE" in
  verify)
    (cd "$E43" && python verify43.py --extra-train "$XD" --tbroot "$O/verify_tb") ;;
  stageA)
    python "$E08/train.py" --exp exp29 --placement all --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400 --u1-loss mined --mine-mode full \
      --nn-weight 1.0 --u1-form unified --arm fixed --lam C --variant exp43A --routing exclusive --lam-club 0 --seed 42 --tb "$O/tb/stageA_s42" ;;
  evalA)
    python "$E40/evalfast.py" --run $A --which final --full --out "$O/eval"
    python "$E42/mon42.py" --run $A --which final --out "$O/mon42" ;;
  stageB)
    R=exp43_B${ARM:?set ARM}_s42
    python "$E43/stage_b.py" --stage-a $A --arm $ARM --extra-train "$XD" --tb "$O/tb/stageB_${ARM}_s42"
    python "$E40/evalfast.py" --run $R --which final --full --out "$O/eval"
    python "$E42/mon42.py" --run $R --which final --out "$O/mon42"
    for w in ep000 ep006 ep018 ep030; do python "$E40/evalfast.py" --run $R --which $w --no-extra --out "$O/eval_snap"; done ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
