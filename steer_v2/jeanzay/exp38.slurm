#!/bin/bash
# STEER V2 Experiment 38: end-to-end residual pathway (Trifeature V2 only). One command per array index from exp38_tasks/<MODE>.txt.
#   MODE=smoke : pre-launch tests (verify38), a 2-epoch exp38 run, its evaluation, the predictor audit on the trained NoCLUB
#                reference, the analysis; ends with "SMOKE OK"
#   MODE=train (12) | eval (129)
#SBATCH --job-name=v2_exp38
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; E08="$S/exp08_steer_preference"; E38="$S/exp38_residual_pathway"
O="$STEER_V2_OUT/exp38_residual_pathway/${EXP38_DATE:?set EXP38_DATE}"; CK="$STEER_V2_OUT/checkpoints"
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
TB=(--exp exp38 --placement all --epochs 200 --cwes --extra-train "$XD" --samples-per-epoch 2400 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --lam-club 0 --routing exclusive)
export E08 E38 O CK
case "$MODE" in
  smoke)
    X="$O/smoke"; mkdir -p "$X"
    python "$E38/verify38.py"
    python "$E08/train.py" --exp exp38 --dry-run --placement all --epochs 2 --cwes --extra-train "$XD" --samples-per-epoch 512 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --lam-club 0 --routing exclusive --seed 42 --arm cond --schedule palora --variant smoke_progressive --resid-schedule progressive
    python "$E38/eval38.py" --run exp38_cond_smoke_progressive_s42 --which final --grad --small --out "$X/eval"
    python "$E38/eval38.py" --run exp38_cond_smoke_progressive_s42 --which ep000 --small --out "$X/eval"
    python "$E38/eval38.py" --run exp29_cond_unifullexcl_club0_s42 --which final --small --out "$X/eval"
    python "$E38/analyze38.py" --root "$X" --ckpts "$CK"
    grep -A3 "Predictor and pathway controls" "$X/summary/EXP38_tables.md" | tail -1 || true
    rm -rf "$CK/exp38_cond_smoke_progressive_s42"
    echo "SMOKE OK" ;;
  train|eval)
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$S/jeanzay/exp38_tasks/$MODE.txt"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; eval "$cmd" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
