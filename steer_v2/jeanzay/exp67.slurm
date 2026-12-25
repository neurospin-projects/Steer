#!/bin/bash
# Exp67 (MM-IMDb). RUNS = comma-separated "what:seed" (comm | factorcl | P | A1 | 54E | SimCLR | shared | vision | text), one per array index
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$SCRATCH/env_steer/bin/activate" || exit 1; export PYTHONPATH="$W/exp67_libs:$W/exp62_libs"; [ -z "$SMOKE" ] || export SMOKE_OUT="$W/icml_outputs/exp67/smoke_$SLURM_ARRAY_JOB_ID"
export OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; cd "$W/steer_v2/exp67_mmimdb" || exit 1
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; echo "run: $c seed $s"; REF="$W/icml_outputs/exp67/exp53/runs/mmimdb/shared_standard_s$s"
case "$c" in
  comm) python comm67.py --seed "$s" ${SMOKE:+--epochs 2 --batches 20};;
  factorcl) python factorcl67.py --seed "$s" ${SMOKE:+--epochs 2 --batches 20};;
  shared) python train67.py --exp exp53 --config shared --seed "$s" ${SMOKE:+--test-epochs 10 --max-batches 6};;
  vision|text) python train67.py --exp exp53 --config "$c" --seed "$s" --reference "$REF" ${SMOKE:+--test-epochs 10 --max-batches 6};;
  *) python train67.py --exp exp58 --config "$c" --seed "$s" ${SMOKE:+--test-epochs 10 --max-batches 6};;
esac; R=$?; echo "FINISHED $c $s failures=$R $(date)"; exit $R
