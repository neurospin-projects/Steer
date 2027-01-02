#!/bin/bash
# Exp96: Vision & Touch, one method: training, then the evaluation of that checkpoint on every target. RUNS = comma-separated "dataset:config:seed[:released]"; one per array index. TEST=1: two epochs of six updates
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; O="$W/icml_outputs"; T=; Q=
[ -z "$TEST" ] || { O="$W/icml_outputs/exp96_smoke_$SLURM_ARRAY_JOB_ID"; T="--test-epochs 2 --max-batches 6"; Q=--quick; mkdir -p "$O"; }
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$O" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VT="$SCRATCH/data/multibench/visionandtouch/vt_full" INFM_CODE="$W/exp94_official/InfMasking" PYTHONPATH="$W/exp62_libs"
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r d c s rel <<< "${A[$SLURM_ARRAY_TASK_ID]}"; echo "run: $d $c seed $s $rel"; cd "$W/steer_v2/exp96_benchmark" || exit 1; R=; [ "$rel" = released ] && R=--released; F=0; X=../exp94_external_baselines/patch94.py
case $c in raw|untrained) ;; *) python $X train96.py --dataset "$d" --config "$c" --seed "$s" $R $T || { echo "FINISHED $d $c $s failures=1"; exit 1; };; esac
python $X eval96.py --dataset "$d" --model "$c@$s" $R $Q || F=1
echo "FINISHED $d $c $s failures=$F $(date)"; exit $F
