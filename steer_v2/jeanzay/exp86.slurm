#!/bin/bash
# Exp86: 54E on AV-MNIST with the penalty on centred outputs. RUNS = comma-separated fix:M:seed (centred|whitened|half|none, 5|15), one per array index. PILOT=1: training and training check only, no test sample is read. TEST=1: compressed run in a separate folder
# Output: icml_outputs/exp86/<fix>_m<M>/exp72/...   Resubmitting continues.
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; I="$W/icml_outputs"; T=
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r x n s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; O="$I/exp86/${x}_m$n"; [ -z "$PILOT" ] || O="$I/exp86/pilot/${x}_m$n"
[ -z "$TEST" ] || { O="$I/exp86_smoke_$SLURM_ARRAY_JOB_ID/${x}_m$n"; T="--test-epochs 10 --max-batches 6"; }
mkdir -p "$O"/{exp72,exp74,exp75/av}
export FIX="$x" M="$n" STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$O" PYTHONPATH="$W/exp62_libs" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM" JOBS=12
S="$W/steer_v2"; m="54E@$s"; F=0; in_() { ( cd "$S/$1" && shift && echo "+ $* $(date +%T)" && python "$@" ) || { F=$((F+1)); echo "FAILED: $*"; }; }
in_ exp86_avmnist_fix train86.py check; [ $F = 0 ] || exit 1
if [ "$n" = 15 ]; then in_ exp86_avmnist_fix train86.py --config 54E --seed "$s" $T; else in_ exp86_avmnist_fix ../exp85_five_preferences/m85.py train86.py --config 54E --seed "$s" $T; fi
[ $F = 0 ] || { echo "FINISHED $x $n $s failures=$F (training)"; exit 1; }
python "$S/exp72_avmnist/health72.py" "$O/exp72/exp58/runs/avmnist/54E_s$s" || echo "HEALTH CHECK FAILED (reported, run kept)"
[ -n "$PILOT" ] || { in_ exp72_avmnist eval72.py --model "$m"; in_ exp75_matched_representation av75.py --model "$m"; in_ exp74_heldout_losses loss74.py --source av --models "$m"; }
echo "FINISHED $x $n $s failures=$F $(date)"; exit $F
