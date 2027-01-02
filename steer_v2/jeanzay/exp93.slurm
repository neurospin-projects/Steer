#!/bin/bash
# Exp93: full Exp54E on folding x tractography (train93.py). CONF="<config>:<rank>:<epochs>", NAME=<folder name>, array = seeds. TEST=1: compressed run with the same launch path, then a restart. Resubmitting continues after the last complete epoch.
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
export STEER_NEURO_CODE="$W/steer_neuro" STEER_NEURO_TRACTO_DIR="$W/steer_neuro_tracto" STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONPATH="$W/exp87_libs:$W/exp62_libs:$W/v1_snapshot" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$W/steer_v2/exp93_neuro_full54E"
IFS=: read -r c r e <<< "$CONF"; O="$W/icml_outputs/exp93/runs/${NAME}_s$s"; x="--config $c --rank $r --epochs $e --seed $s --split $W/icml_outputs/exp93/split_ukb.json"; echo "$NAME: $x"
[ -n "$SPEED" ] && python "$W/icml_outputs/exp93/sp93.py" "$PWD" 4
if [ -n "$TEST" ]; then O="$W/icml_outputs/exp93_smoke/$SLURM_JOB_ID"; x="$x --test-batches 8 --test-subjects 2000 --monitor 512"; python train93.py --out "$O" $x --stop-after 5 && python train93.py --out "$O" $x; else python train93.py --out "$O" $x; fi
r=$?; echo "FINISHED $NAME seed $s exit $r $(date)"; exit $r
