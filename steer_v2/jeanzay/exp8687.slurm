#!/bin/bash
# Exp86-N (X=86n, ordinary negatives) and Exp87-D (X=87d, delayed steering). RUNS = comma-separated "tri:trifeature:both:42" (A1 then 54E) | "mm:mmimdb:A1:42" | "av:avmnist:54E:42", one per array index. Training with 15 preferences, then the evaluations of the original runs.
# Everything is written in icml_outputs/exp86n or exp87d (inputs are links). Resubmitting continues. TEST=1: compressed training, separate folder. SKIP=1: training only
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
echo "started on $(hostname) $(date)"; module purge; W="$SCRATCH/icml_v2"; source "$SCRATCH/env_steer/bin/activate" || exit 1; I="$W/icml_outputs"; T=; case $X in 86n) export ABL=ordinary; Q=std;; 87d) export ABL=delayed; Q=delayed;; *) exit 1;; esac; O="$I/exp$X"
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f d c s <<< "${A[$SLURM_ARRAY_TASK_ID]}"
[ -z "$TEST" ] || { O="$I/exp${X}_smoke_$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID"; T="--test-epochs 10 --max-batches 6"; }
mkdir -p "$O"/{checkpoints,steer_exp50/eval,steer_exp50/eval_edges,steer_exp50_lr,tri,exp58,exp63,exp64/F/exp63,exp64/C/exp63,exp67,exp68b/eval,exp69/mm,exp69/mmscores,exp72,exp74,exp75/mm,exp75/av}
for x in datasets exp03_texture_redesign exp07_final_benchmark_ssl exp14_datascale exp22_mined_positives exp53 exp62; do [ -e "$I/$x" ] && [ ! -e "$O/$x" ] && ln -sn "$I/$x" "$O/$x" 2>/dev/null; done; for x in data backbones comm factorcl; do [ -e "$I/exp67/$x" ] && [ ! -e "$O/exp67/$x" ] && ln -sn "$I/exp67/$x" "$O/exp67/$x" 2>/dev/null; done
for x in "$I"/exp63/sentiment_*.npz; do ln -sn "$x" "$O/exp63/" 2>/dev/null; done; for g in F C; do for x in "$I"/exp64/$g/exp63/sentiment_*.npz; do [ -e "$x" ] && ln -sn "$x" "$O/exp64/$g/exp63/" 2>/dev/null; done; done
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$O" V1_CKPT_ROOT="$W/v1_ckpts/multibench" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM" JOBS=12
export MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"
S="$W/steer_v2"; m="$c@$s"; F=0; echo "run: $f $d $c seed $s -> $O"; r() { echo "+ $* $(date +%T)"; python "$@" || { F=$((F+1)); echo "FAILED: $*"; }; }; in_() { ( cd "$S/$1" && shift && echo "+ $* $(date +%T)" && python "$@" ) || { F=$((F+1)); echo "FAILED: $*"; }; }
R85="$S/exp86n_ordinary_negatives/ablate.py"; p_() { [ $X = 86n ] || python "$R85" same "$@" || echo "COMPARISON WITH P NOT POSSIBLE"; }      # delayed runs: weights at the end of the blind phase against P
; trained() { [ $F = 0 ] || { echo "FINISHED $f $d $c $s failures=$F (training) $(date)"; exit 1; }; echo "trained $(date)"; [ -z "$SKIP" ] || { echo "FINISHED $f $d $c $s failures=0 (training only)"; exit 0; }; }
[ "$f" = tri ] || export PYTHONPATH="$W/exp62_libs"
case $f in
tri) cd "$STEER_V1_ROOT"; export OMP_NUM_THREADS=8; K="$O/checkpoints"; B="$K/steer_exp50_lr_A1_s$s"; r "$R85" check
  if [ -n "$TEST" ]; then r "$R85" trifeature_A1 --seed "$s" --until 2 --workers 20; r "$R85" trifeature_54E --seed "$s" --branch scratch --test-epochs 10 --workers 20; echo "FINISHED $f test failures=$F $(date)"; exit $F; fi
  for u in 30 200; do [ $F = 0 ] && r "$R85" trifeature_A1 --seed "$s" --until $u --workers 20; done; [ $F = 0 ] && r "$R85" trifeature_54E --seed "$s" --workers 20; trained
  p_ "$B/snapshots/ep030" "$I/checkpoints/steer_exp50_lr_P_s$s/snapshots/ep030"; N="$K/steer_exp50_A1_s$s"; mkdir -p "$N"; cp "$B/snapshots/ep200/"* "$B/train_log.json" "$N/" || F=$((F+1))
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for x in A1 54E; do n=${x}${Q}_s$s; q="$O/tri/$n"; mkdir -p "$q"; [ -f "$q/features/$n/audit.json" ] || r "$S/exp55_downstream/extract55.py" --name "$n" --ck "$K/steer_exp50_${x}_s$s" --seed "$s" --out "$q" --workers 16
    for g in full cvlow cvrep labrep labels norm mlp cvrepmore; do r "$S/exp55_downstream/run55.py" --root "$q" --stage $g --models "$n" --n-jobs 24; done
    in_ exp69_unified_heads tri69.py --root "$q" --model "$n" --n-jobs 24; r "$S/exp75_matched_representation/tri75.py" --root "$q" --model "$n" --tag "$n" --n-jobs 23; in_ exp74_heldout_losses loss74.py --source tri --models "$x@$s"
    [ -f "$O/steer_exp50/eval/steer_exp50_${x}_s$s.json" ] || r "$S/steer_exp50/eval50.py" --run "steer_exp50_${x}_s$s" --out "$O/steer_exp50/eval" --n-jobs 22; done;;
own) cd "$S"; r "$R85" exp53_realdata/train53.py --exp exp58 --dataset "$d" --config "$c" --sampling controlled --seed "$s" $T; trained; r exp58_realdata_steer/eval58.py --dataset "$d" --models "exp58/$m"; r exp63_official_evaluation/eval63.py --dataset "$d" --models "exp58/$m";;
F|C) cd "$S"; r "$R85" exp64_matched_pipelines/train64.py --family "$f" --dataset "$d" --config "$c" --seed "$s" $T; trained; r exp64_matched_pipelines/eval64.py --family "$f" --dataset "$d" --models "exp58/$m"; in_ exp69_unified_heads eval69.py --family "$f" --dataset "$d" --model "$m";;
mm) export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; cd "$S"; B="$O/exp67"; r "$R85" exp67_mmimdb/train67.py --exp exp58 --config "$c" --seed "$s" $T; [ -n "$TEST" ] || p_ "$B/exp58/runs/mmimdb/${c}_s$s/snapshots/ep010" "$I/exp67/exp58/runs/mmimdb/P_s$s/snapshots/ep010"; trained
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; in_ exp67_mmimdb eval67.py --model "$m" --root "$B"; in_ exp69_unified_heads eval69mm.py --model "$m" --root "$B" --out "$O/exp69/mm"; in_ exp69_unified_heads scores69mm.py --model "$m" --root "$B" --out "$O/exp69/mmscores"; in_ exp75_matched_representation mm75.py --model "$m" --root "$B" --out "$O/exp75/mm"
  for p in 0/3 1/3 2/3; do in_ exp68b_representations eval68b.py --model "$m" --part $p --root "$B" --out "$O/exp68b/eval"; done; in_ exp74_heldout_losses loss74.py --source mm --models "$m";;
av) cd "$S"; r "$R85" exp72_avmnist/train72.py --config "$c" --seed "$s" $T; trained; python exp72_avmnist/health72.py "$O/exp72/exp58/runs/avmnist/${c}_s$s" || echo "HEALTH CHECK FAILED (reported, run kept)"; in_ exp72_avmnist eval72.py --model "$m"; in_ exp75_matched_representation av75.py --model "$m"; in_ exp74_heldout_losses loss74.py --source av --models "$m";;
esac
case $f in own|F|C) case $d in humor|mosei_multitask) in_ exp75_matched_representation rep75.py --family "$f" --dataset "$d" --models "$m"; in_ exp74_heldout_losses loss74.py --source "$f:$d" --models "$m";; esac; [ "$d" = mosei_multitask ] && in_ exp69_unified_heads eval69nn.py --family "$f" --models "$m";; esac
echo "FINISHED $f $d $c $s failures=$F $(date)"; exit $F
