#!/bin/bash
# Exp87: 54E on folding x tractography, V1 protocol, 5 preferences per update. One seed per array index (--array=42-46). TEST=1: compressed run (10 epochs of 30 updates) with the exact launch path, then a restart. Resubmitting continues.
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; D="$WORK/prism_neuro"; s=$SLURM_ARRAY_TASK_ID; O="$W/icml_outputs/exp87/runs/54E_m5_s$s"
export STEER_NEURO_SIDE=left STEER_NEURO_COHORT=ukb STEER_NEURO_CHAMPO_CKPT="$D/champollion_ckpt_left/best_model_weights.pt" STEER_NEURO_ALMA_CKPT="$D/alma_ckpt_left/ConvNet_final.ckpt" STEER_NEURO_ALMA_CROP_DIR="$D/alma_crops_left/WholeBrain" STEER_NEURO_CHAMPO_SUBJECT_CSV=/lustre/fswork/projects/rech/miu/commun/Input/UkBioBank40/crops/2mm/S.C.-sylv./mask/Lskeleton_subject.csv
export STEER_NEURO_CODE="$W/steer_neuro" STEER_NEURO_TRACTO_DIR="$W/steer_neuro_tracto" STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONPATH="$W/exp87_libs:$W/exp62_libs" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$W/steer_v2/exp87_neuro_54E"
if [ -n "$VARS" ]; then                                             # Exp87b pilots, seed 41: VARS = name:arguments with + for spaces, comma-separated, one per array index
  IFS=, read -ra A <<< "$VARS"; IFS=: read -r n x <<< "${A[$s]}"; x="${x//+/ } --holdout 2000"; O="$W/icml_outputs/exp87/pilot/${n}_s41"; if [ -n "$TEST" ]; then O="$W/icml_outputs/exp87_smoke_$SLURM_ARRAY_JOB_ID/$n"; x="$x --epochs 10 --test-batches 12 --test-subjects 2000"; fi; echo "pilot $n: $x"; python train87.py --seed 41 --out "$O" $x
elif [ -n "$TEST" ]; then O="$W/icml_outputs/exp87_smoke_$SLURM_ARRAY_JOB_ID/54E_m5_s$s"; python train87.py --seed "$s" --out "$O" --epochs 10 --test-batches 30 --test-subjects 2000 --stop-after 6 && python train87.py --seed "$s" --out "$O" --epochs 10 --test-batches 30 --test-subjects 2000
else O="$W/icml_outputs/exp87/runs/${NAME:-54E}_m5_s$s"; python train87.py --seed "$s" --out "$O" ${EXTRA//+/ }; fi                       # Exp87b: NAME and EXTRA (arguments with + for spaces)
echo "FINISHED seed $s exit $? $(date)"
