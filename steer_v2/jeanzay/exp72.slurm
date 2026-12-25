#!/bin/bash
# Exp72 (AV-MNIST): training, health check, evaluation of one model. RUNS = comma-separated "config:seed" (P A1 54E SimCLR shared CoMM FactorCL raw), one per array index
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
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM" PYTHONPATH="$W/exp62_libs" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O="$W/icml_outputs/exp72"; [ -z "$SMOKE" ] || { O="$O/smoke_$SLURM_ARRAY_JOB_ID"; export SMOKE_OUT="$O"; }
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; echo "run: $c seed $s"; cd "$W/steer_v2/exp72_avmnist" || exit 1; F="$O/exp58/runs/avmnist/${c}_s$s"; [ "$c" = shared ] && F="$O/exp53/runs/avmnist/shared_standard_s$s"
if [ "$c" != raw ]; then python train72.py --config "$c" --seed "$s" ${SMOKE:+--test-epochs 10 --max-batches 25} || exit 1; python health72.py "$F"; H=$?; else H=0; fi
python eval72.py --model "$c@$s" ${SMOKE:+--fast}; R=$?; echo "FINISHED $c $s health=$H evaluation=$R $(date)"; exit $R
