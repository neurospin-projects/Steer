#!/bin/bash
# Exp79: one CLIP (shared) or GMC run, training then all its evaluations. RUNS = comma-separated "pipeline:dataset:method:seed", pipeline own F C mm av; one per array index. An existing output is kept, so a resubmission only does what is missing. TEST=1: two epochs, separate folder
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; O="$W/icml_outputs"; T=
[ -z "$TEST" ] || { O="$W/icml_outputs/exp79_smoke_$SLURM_ARRAY_JOB_ID"; T="--test-epochs 2 --max-batches 5"; mkdir -p "$O"; }
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$O" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM" PYTHONPATH="$W/exp62_libs"
export MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f d c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; echo "run: $f $d $c seed $s"; S="$W/steer_v2"; cd "$S" || exit 1; m="$c@$s"; F=0; r() { echo "+ $*"; python exp79_clip_gmc/patch79.py "$@" || { F=$((F+1)); echo "FAILED: $*"; }; }
case $f in
own) if [ "$c" = GMC ]; then r exp58_realdata_steer/base58.py --dataset "$d" --method GMC --sampling controlled --seed "$s" $T; else r exp53_realdata/train53.py --exp exp58 --dataset "$d" --config shared --sampling controlled --seed "$s" $T; fi
  [ $F = 0 ] || exit 1; echo "trained $(date)"; r exp58_realdata_steer/eval58.py --dataset "$d" --models "exp58/$m"; r exp63_official_evaluation/eval63.py --dataset "$d" --models "exp58/$m";;
F|C) if [ "$c" = GMC ]; then r exp79_clip_gmc/train79.py --family "$f" --dataset "$d" --seed "$s" $T; else r exp64_matched_pipelines/train64.py --family "$f" --dataset "$d" --config shared --seed "$s" $T; fi
  [ $F = 0 ] || exit 1; echo "trained $(date)"; r exp64_matched_pipelines/eval64.py --family "$f" --dataset "$d" --models "exp58/$m";;
mm) export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; [ -z "$TEST" ] || { export SMOKE_OUT="$O/exp67"; mkdir -p "$O/exp67"; ln -s "$W/icml_outputs/exp67/data" "$W/icml_outputs/exp67/backbones" "$O/exp67/"; }; B="$O/exp67"
  if [ "$c" = GMC ]; then r exp79_clip_gmc/train79.py --family mm --dataset mmimdb --seed "$s" $T; [ $F = 0 ] || exit 1; echo "trained $(date)"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; r exp67_mmimdb/eval67.py --model "$m" --root "$B" --track AB; r exp69_unified_heads/scores69mm.py --model "$m" --root "$B" --out "$O/exp69/mmscores"; fi
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; r exp75_matched_representation/mm75.py --model "$m" --root "$B" --out "$O/exp75/mm";;
av) [ -z "$TEST" ] || export SMOKE_OUT="$O/exp72"
  if [ "$c" = GMC ]; then r exp72_avmnist/train72.py --config GMC --seed "$s" $T; [ $F = 0 ] || exit 1; echo "trained $(date)"; r exp72_avmnist/eval72.py --model "$m"; fi; mkdir -p "$O/exp75/av"; r exp75_matched_representation/av75.py --model "$m";;
esac
case $f in own|F|C) case $d in humor|mosei_multitask) r exp75_matched_representation/rep75.py --family "$f" --dataset "$d" --models "$m";; esac; [ "$d" = mosei_multitask ] && r exp69_unified_heads/eval69nn.py --family "$f" --models "$m";; esac
echo "FINISHED $f $d $c $s failures=$F $(date)"; exit $F
