#!/bin/bash
# Exp92: Exp54E recipe on folding x tractography. Pilots (default): array 0-3, seed 41, 2,000 subjects kept out. Final: FINAL="<arguments with + for spaces>", array 42-46. TEST=1: compressed run with the same launch path, then a restart. Resubmitting continues.
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; D="$WORK/prism_neuro"; s=$SLURM_ARRAY_TASK_ID
export STEER_NEURO_SIDE=left STEER_NEURO_COHORT=ukb STEER_NEURO_CHAMPO_CKPT="$D/champollion_ckpt_left/best_model_weights.pt" STEER_NEURO_ALMA_CKPT="$D/alma_ckpt_left/ConvNet_final.ckpt" STEER_NEURO_ALMA_CROP_DIR="$D/alma_crops_left/WholeBrain" STEER_NEURO_CHAMPO_SUBJECT_CSV=/lustre/fswork/projects/rech/miu/commun/Input/UkBioBank40/crops/2mm/S.C.-sylv./mask/Lskeleton_subject.csv
export STEER_NEURO_CODE="$W/steer_neuro" STEER_NEURO_TRACTO_DIR="$W/steer_neuro_tracto" STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONPATH="$W/exp87_libs:$W/exp62_libs" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$W/steer_v2/exp92_neuro_exact54E"
A=("last15 --scope last_stage --ratio .15" "full15 --scope full --ratio .15" "full30 --scope full --ratio .30" "base15 --scope full --ratio .15 --base")
if [ -n "$FINAL" ]; then n="final_s$s"; x="--seed $s ${FINAL//+/ }"; O="$W/icml_outputs/exp92/runs/54E_s$s"; else v="${A[$s]}"; n="${v%% *}"; x="--seed 41 --holdout 2000 ${v#* }"; O="$W/icml_outputs/exp92/pilot/${n}_s41"; fi
echo "$n: $x"
if [ -n "$TEST" ]; then O="$W/icml_outputs/exp92_smoke/$SLURM_ARRAY_JOB_ID/$n"; x="$x --test-batches 12 --test-subjects 2000"; python train92.py --out "$O" $x --stop-after 6 && python train92.py --out "$O" $x; else python train92.py --out "$O" $x; fi
r=$?; echo "FINISHED $n exit $r $(date)"; exit $r
