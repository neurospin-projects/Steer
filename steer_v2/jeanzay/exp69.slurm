#!/bin/bash
# Exp69, evaluation only. RUNS = "family:dataset:model@seed,…"; family mm = MM-IMDb (eval69mm.py), tri = TriFeature (tri69.py); own|F|C:nn:all = MOSEI without neutral samples (eval69nn.py)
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
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f d m <<< "${A[$SLURM_ARRAY_TASK_ID]}"; cd "$W/steer_v2/exp69_unified_heads" || exit 1
if [ "$f" = mm ]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; if [ "$d" = scores ]; then python scores69mm.py --model "$m" --root "$W/icml_outputs/exp67" --out "$W/icml_outputs/exp69/mmscores"; else python eval69mm.py --model "$m" --root "$W/icml_outputs/exp67" --out "$W/icml_outputs/exp69/mm"; fi; R=$?
elif [ "$f" = tri ]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; T="$W/icml_outputs/exp69/tri_root"; [[ "$m" == *_s4[34] ]] && T="$W/icml_outputs/exp56/$m"; python tri69.py --root "$T" --model "$m" --n-jobs 24; R=$?
else export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 JOBS=12 PYTHONPATH="$W/exp62_libs" COMM_CODE="$W/exp62_/official/CoMM" MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"; if [ "$d" = nn ]; then python eval69nn.py --family "$f"; else python eval69.py --family "$f" --dataset "$d" --model "$m"; fi; R=$?; fi
echo "FINISHED $f $d $m failures=$R $(date)"; exit $R
