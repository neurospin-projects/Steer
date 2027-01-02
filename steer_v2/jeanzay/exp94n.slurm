#!/bin/bash
# Exp94: DeCUR, FOCALnoTemp, CrossSelf and InfMasking on neuroimaging (neuro94.py); otherwise exp93b.slurm. Exp93: external methods under the STEER protocol (base93.py). METHOD=CLIP|SimCLR|GMC|CoMM|FactorCL, array = seeds. TEST=1: compressed run of all five with a restart. Resubmitting continues after the last complete epoch.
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
export INFM_CODE="$W/exp94_official/InfMasking" STEER_NEURO_CODE="$W/steer_neuro" STEER_NEURO_TRACTO_DIR="$W/steer_neuro_tracto" STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONPATH="$W/exp87_libs:$W/exp62_libs:$W/v1_snapshot" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$W/steer_v2/exp93_neuro_full54E"
x="--epochs 40 --seed $s --split $W/icml_outputs/exp93/split_ukb.json"; r=0
if [ -n "$TEST" ]; then for m in ${TESTM:-DeCUR FOCALnoTemp}; do O="$W/icml_outputs/exp94_smoke_neuro/$SLURM_JOB_ID/$m"; y="--method $m --epochs 4 --seed $s --split $W/icml_outputs/exp93/split_ukb.json --test-batches 12 --test-subjects 2000 --monitor 512"; python ../exp94_external_baselines/neuro94.py --out "$O" $y --stop-after 2 && python ../exp94_external_baselines/neuro94.py --out "$O" $y || r=1; done; else python ../exp94_external_baselines/neuro94.py --method $METHOD --out "$W/icml_outputs/exp93/runs/${METHOD}_s$s" $x; r=$?; fi
echo "FINISHED $METHOD seed $s exit $r $(date)"; exit $r
