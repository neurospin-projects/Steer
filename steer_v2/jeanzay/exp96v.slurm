#!/bin/bash
# Exp96: authors' code of InfMasking and CoMM on Vision & Touch, released split. RUNS = comma-separated "task:model:seed"; one per array index. TEST=1: two epochs, 12 files
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; O="$W/icml_outputs/exp96/official"; T=
[ -z "$TEST" ] || { O="$W/icml_outputs/exp96_smoke_$SLURM_ARRAY_JOB_ID"; T="--epochs 2 --files 12"; }
export PYTHONPATH="$W/exp62_libs" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3; mkdir -p "$O" "$JOBSCRATCH/vt"; cp "$SCRATCH"/data/multibench/visionandtouch/vt_full/* "$JOBSCRATCH/vt/"; cp -r "$W/exp94_official/InfMasking" "$JOBSCRATCH/inf"
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r t m s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; echo "run: $t $m seed $s"
python "$W/steer_v2/exp96_benchmark/run_vt.py" --task "$t" --model "$m" --seed "$s" --official "$JOBSCRATCH/inf" --cache "$JOBSCRATCH/vt" --out "$O" --workers 22 $T; r=$?; echo "FINISHED $t $m $s failures=$r $(date)"; exit $r
