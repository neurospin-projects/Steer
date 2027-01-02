#!/bin/bash
# Exp94: one external baseline, training then all its evaluations. RUNS = comma-separated "pipeline:dataset:method:seed", pipeline own F C mm av tri, CI and mmI = released InfMasking recipe scored in C and mm; one per array index. Every output is kept, so a resubmission only does what is missing. TEST=1: two epochs, separate folder
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; O="$W/icml_outputs"; T=; TT=
[ -z "$TEST" ] || { O="$W/icml_outputs/exp94_smoke_$SLURM_ARRAY_JOB_ID"; T="--test-epochs 2 --max-batches 5"; TT="--epochs 2 --test-batches 4"; mkdir -p "$O"; }
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$O" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM" INFM_CODE="$W/exp94_official/InfMasking" PYTHONPATH="$W/exp62_libs"
export MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f d c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"; echo "run: $f $d $c seed $s"; S="$W/steer_v2"; cd "$S" || exit 1; m="$c@$s"; F=0; r() { echo "+ $*"; python exp94_external_baselines/patch94.py "$@" || { F=$((F+1)); echo "FAILED: $*"; }; }; done_() { [ $F = 0 ] || exit 1; echo "trained $(date)"; }
case $f in
tri) cd "$STEER_V1_ROOT"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 STEER_V2_OUT="$W/icml_outputs"; python "$S/exp94_external_baselines/tri94.py" --method "$c" --seed "$s" --out "$O/exp94" $TT || F=1;;
own) r exp58_realdata_steer/base58.py --dataset "$d" --method "$c" --sampling controlled --seed "$s" $T; done_; r exp58_realdata_steer/eval58.py --dataset "$d" --models "exp58/$m"; r exp63_official_evaluation/eval63.py --dataset "$d" --models "exp58/$m";;
F|C) r exp94_external_baselines/train94.py --family "$f" --dataset "$d" --method "$c" --seed "$s" $T; done_; r exp64_matched_pipelines/eval64.py --family "$f" --dataset "$d" --models "exp58/$m";;
CI) Q="$JOBSCRATCH/inf"; cp -r "$INFM_CODE" "$Q"; q=${d/_multitask/}; declare -A P=([mosi]=mosi/mosi_data.pkl [mosei]=mosei/mosei_senti_data.pkl [humor]=humor/humor.pkl [sarcasm]=sarcasm/sarcasm.pkl); OMP_NUM_THREADS=8 python exp94_external_baselines/run_inf.py --dataset "$q" --seed "$s" --official "$Q" --data "$D/${P[$q]}" --out "$O/exp62/runs" --epochs $([ -z "$TEST" ] && echo 100 || echo 2) || F=1; done_; export SEED=$s; r exp64_matched_pipelines/official_cells.py --family C --dataset "$d"; f=C;;
mmI) export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/inf"; mkdir -p "$OFFICIAL_CODE"; cp -r "$INFM_CODE" "$OFFICIAL_CODE/CoMM"; B="$O/exp67"; [ -z "$TEST" ] || { export SMOKE_OUT="$B"; mkdir -p "$B"; ln -sfn "$W/icml_outputs/exp67/data" "$B/data"; ln -sfn "$W/icml_outputs/exp67/backbones" "$B/backbones"; }
  r exp67_mmimdb/comm67.py --seed "$s" --epochs $([ -z "$TEST" ] && echo 70 || echo "2 --batches 20"); done_; export OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; r exp67_mmimdb/eval67.py --model "$m" --root "$B" --track AB; r exp69_unified_heads/scores69mm.py --model "$m" --root "$B" --out "$O/exp69/mmscores"; r exp75_matched_representation/mm75.py --model "$m" --root "$B" --out "$O/exp75/mm";;
mm) export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; [ -z "$TEST" ] || { export SMOKE_OUT="$O/exp67"; mkdir -p "$O/exp67"; ln -sfn "$W/icml_outputs/exp67/data" "$O/exp67/data"; ln -sfn "$W/icml_outputs/exp67/backbones" "$O/exp67/backbones"; }; B="$O/exp67"
  r exp94_external_baselines/train94.py --family mm --dataset mmimdb --method "$c" --seed "$s" $T; done_; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; [[ $c != DeCUR* ]] || export SLURM_CPUS_PER_TASK=8 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3   # 16,384 columns: 24 workers exceed the memory and the pool hangs
  r exp67_mmimdb/eval67.py --model "$m" --root "$B" --track AB; r exp69_unified_heads/scores69mm.py --model "$m" --root "$B" --out "$O/exp69/mmscores"; r exp75_matched_representation/mm75.py --model "$m" --root "$B" --out "$O/exp75/mm";;
av) [ -z "$TEST" ] || export SMOKE_OUT="$O/exp72"; r exp72_avmnist/train72.py --config "$c" --seed "$s" $T; done_; r exp72_avmnist/eval72.py --model "$m"; mkdir -p "$O/exp75/av"; [ "$c" = InfMasking ] || r exp75_matched_representation/av75.py --model "$m";;
esac
case $f in own|F|C) case $d in humor|mosei_multitask) r exp75_matched_representation/rep75.py --family "$f" --dataset "$d" --models "$m";; esac; [ "$d" = mosei_multitask ] && r exp69_unified_heads/eval69nn.py --family "$f" --models "$m";; esac
echo "FINISHED $f $d $c $s failures=$F $(date)"; exit $F
