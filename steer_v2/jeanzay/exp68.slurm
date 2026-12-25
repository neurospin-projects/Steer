#!/bin/bash
# Exp68. JOB=train: RUNS = "strength:seed,…"    JOB=eval: MODELS = names of eval67.py (54E_m025@42,…), root exp68    SMOKE=1: ten short epochs, for the endpoint check
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; N=2; [ "$JOB" = eval ] && N=1
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$SCRATCH/env_steer/bin/activate" || exit 1; export PYTHONPATH="$W/exp67_libs:$W/exp62_libs"; export OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"
if [ "$JOB" = eval ]; then IFS=, read -ra A <<< "$MODELS"; m="${A[$SLURM_ARRAY_TASK_ID]}"; cd "$W/steer_v2/exp67_mmimdb"; python eval67.py --model "$m" --root "$W/icml_outputs/exp68"; R=$?; echo "FINISHED eval $m failures=$R $(date)"; exit $R; fi
if [ "$JOB" = diag ]; then cd "$W/steer_v2/exp68_removal_strength"; python diag68.py; exit $?; fi
if [ "$JOB" = reps ]; then IFS=, read -ra A <<< "$MODELS"; IFS=: read -r m p <<< "${A[$SLURM_ARRAY_TASK_ID]}"; r=exp67; [[ "$m" == *_m0* ]] && r=exp68; cd "$W/steer_v2/exp68b_representations"; python eval68b.py --model "$m" --part "$p" --root "$W/icml_outputs/$r" --out "$W/icml_outputs/exp68b/eval"; R=$?; echo "FINISHED reps $m $p failures=$R $(date)"; exit $R; fi
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; echo "run: strength $c seed $s"; cd "$W/steer_v2/exp68_removal_strength"; [ -z "$SMOKE" ] || export SMOKE_OUT="$W/icml_outputs/exp68/smoke_$SLURM_ARRAY_JOB_ID"; python train68.py --strength "$c" --seed "$s" ${SMOKE:+--test-epochs 10 --max-batches 6}; R=$?; echo "FINISHED strength $c seed $s failures=$R $(date)"; exit $R
