#!/bin/bash
# One matched run per task (Exp64). RUNS = comma-separated "family:dataset:config:seed", one per array index. TEST = extra options of train53.py for a smoke test (separate output folder). Resubmitting continues an interrupted run.
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$SCRATCH/env_steer/bin/activate" || exit 1; [ -z "$TEST" ] || export STEER_V2_OUT="$W/icml_outputs/exp64/smoke_$SLURM_ARRAY_JOB_ID"
export MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f d c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; cd "$W/steer_v2/exp64_matched_pipelines" || exit 1; echo "run: family $f $d $c seed $s"
python train64.py --family "$f" --dataset "$d" --config "$c" --seed "$s" $TEST; R=$?; echo "FINISHED $f $d $c $s failures=$R $(date)"; exit $R
