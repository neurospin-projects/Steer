#!/bin/bash
# JOB=comp: complementarity of Exp65, RUNS = "own|C|F:dataset:model[@seed]:[--preferences]".
# Evaluation of one matched run per task (Exp64). RUNS as in exp64.slurm ("family:dataset:config:seed"); config "refs" = raw features, length and untrained encoder of the pipeline. Family "own" = the Exp58 models with their own data (Exp63).
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1
export PYTHONPATH="$W/exp62_libs" COMM_CODE="$W/exp62_/official/CoMM" STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
export MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"
[ "$JOB" = comp ] && { IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f d m x <<< "${A[$SLURM_ARRAY_TASK_ID]}"; cd "$W/steer_v2/exp65_complementarity"; echo "run: comp $f $d $m $x"; [ "$f" = own ] && f=; python comp65.py ${f:+--family $f} --dataset "$d" --models "$m" $x; R=$?; echo "FINISHED comp $f $d $m $x failures=$R $(date)"; exit $R; }
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f d c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; cd "$W/steer_v2/exp64_matched_pipelines" || exit 1; echo "run: family $f $d $c seed $s"
M="exp58/$c@$s"; [ "$c" = refs ] && M="raw length untrained"
if [ "$f" = own ]; then [ "$c" = refs ] && M="raw length untrained exp53/joint exp53/vision exp53/text exp53/shared_controlled"; python ../exp63_official_evaluation/eval63.py --dataset "$d" --models $M; else python eval64.py --family "$f" --dataset "$d" --models $M; fi; R=$?; echo "FINISHED $f $d $c $s failures=$R $(date)"; exit $R
