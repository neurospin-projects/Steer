#!/bin/bash
# STEER V2 exp03: U2 (texture) redesign audit. No STEER training.
# Array task 0 = original tri15_corr00 (reference, read only), 1/2/3 = candidates A/B/C.
#   1-3: generate dataset -> construction checks -> random frozen AlexNet 1-shot (exp01 protocol)
#   all: pixel-statistic baselines -> supervised reference + augmentation check (resnet18, alexnet x none, simclr; 3 seeds)
#SBATCH --job-name=v2_exp03
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/pareto_ssl_multibench"
export STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
source "$SCRATCH/env_jeanzay/bin/activate"
cd "$SCRATCH/icml_v2"
PF="$STEER_V2_OUT/logs/preflight_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"
bash steer_v2/jeanzay/preflight_exp01.sh | tee "$PF"
grep -q "PREFLIGHT PASSED" "$PF" || { echo "preflight failed -- experiment NOT run"; exit 1; }
D=steer_v2/exp03_texture_redesign
CANDS=(orig A B C)
C=${CANDS[$SLURM_ARRAY_TASK_ID]}
if [ "$C" = orig ]; then
  DATA="$STEER_V1_ROOT/CoMM/data/tri15_corr00"; TAG=orig
else
  DATA="$STEER_V2_OUT/datasets/tri15_u2$C"; TAG=u2$C
  [ -f "$DATA/metadata.json" ] || python $D/generate.py --cand $C --workers 16
  python $D/checks.py --data "$DATA" --tag $TAG
  python steer_v2/exp01_random_frozen/run.py --data-dir "$DATA" --device cuda --phase exp03 --tag random_alexnet_1shot_$TAG
fi
python $D/pixel_baselines.py --data "$DATA" --tag $TAG
for ARCH in resnet18 alexnet; do for AUG in simclr none; do python $D/supervised.py --data "$DATA" --tag $TAG --arch $ARCH --train-aug $AUG; done; done
