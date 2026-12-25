#!/bin/bash
# One official run per task. RUNS = comma-separated "code:dataset:method:width:seed" (code = factorcl | comm), one per array index. EPOCHS = 100 (other values: smoke test, separate output folder).
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1
export PYTHONPATH="$W/exp62_libs" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r c d m w s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; E=${EPOCHS:-100}; O="$W/icml_outputs/exp62/runs"; [ "$E" = 100 ] || O="$W/icml_outputs/exp62/smoke_$SLURM_ARRAY_JOB_ID"
declare -A F=([mosi]=mosi/mosi_data.pkl [mosei]=mosei/mosei_senti_data.pkl [humor]=humor/humor.pkl [sarcasm]=sarcasm/sarcasm.pkl); P="$SCRATCH/data/multibench/${F[$d]}"; [ -f "$P" ] || { echo "no data $P"; exit 1; }
# every task works in its own copy of the official code (Hydra and Lightning write next to it)
T="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$T"; cd "$W/steer_v2/exp62_official_reproduction"; echo "run: $c $d $m $w seed $s epochs $E"
if [ "$c" = comm ]; then python run_comm.py --dataset "$d" --seed "$s" --official "$T" --data "$P" --out "$O" --epochs "$E" --workers 14; else python run_factorcl.py --dataset "$d" --method "$m" --width "$w" --seed "$s" --official "$T" --data "$P" --out "$O" --epochs "$E"; fi
R=$?; echo "FINISHED $c $d $m $w $s failures=$R $(date)"; exit $R
