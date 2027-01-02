#!/bin/bash
# Exp95: probe scores of existing MM-IMDb networks (no training). MODELS = comma-separated list, one per array index
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; O="$W/icml_outputs"; IFS=, read -ra A <<< "$MODELS"; m=${A[$SLURM_ARRAY_TASK_ID]}; echo "model $m $(date)"
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$O" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1 OFFICIAL_CODE="$JOBSCRATCH/official" PYTHONPATH="$W/exp67_libs:$W/exp62_libs" INFM_CODE="$W/exp94_official/InfMasking"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; cd "$W/steer_v2" || exit 1
[[ $m != DeCUR* ]] || export SLURM_CPUS_PER_TASK=8 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3   # 16,384 columns: 24 workers exceed the memory
python exp94_external_baselines/patch94.py exp95_mmimdb_genre_f1/score95.py --model "$m" --root "$O/exp67" --out "$O/${OUT95:-exp95}" --stored "$O" $QUICK; r=$?; echo "FINISHED $m exit $r $(date)"; exit $r
