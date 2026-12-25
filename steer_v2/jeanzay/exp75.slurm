#!/bin/bash
# Exp75, encoders, heads, encoders + heads of existing checkpoints (no training). RUNS = "mm|own/<dataset>|F/<dataset>|C/<dataset>:model@seed+model@seed,…"
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM"
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f m <<< "${A[$SLURM_ARRAY_TASK_ID]}"; cd "$W/steer_v2/exp75_matched_representation" || exit 1
if [ "$f" = mm ]; then export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; else export PYTHONPATH="$W/exp62_libs"; fi
export MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"
if [ "$f" = mm ]; then R=0; for k in ${m//+/ }; do python mm75.py --model "$k" --root "$W/icml_outputs/exp67" --out "$W/icml_outputs/exp75/mm" || R=1; done; else python rep75.py --family "${f%%/*}" --dataset "${f#*/}" --models ${m//+/ }; R=$?; fi; echo "FINISHED $f $m failures=$R $(date)"; exit $R
