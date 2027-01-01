#!/bin/bash
# Exp88: standardised encoder output. RUNS = comma-separated "dataset:variant:seed", one per array index; dataset av | mm | tri; variant P_Std | A1_PrefStd | 54E_FixedStd | 54E_PrefStd. Training with 15 preferences, then the evaluations of the original runs.
# One output tree per variant, icml_outputs/exp88/<variant>, inputs are links to the original tree. Resubmitting continues. CHECK=1: numerical checks only. TEST=1: compressed training, held-out losses, separate folder. SKIP=1: training only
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
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r f v s <<< "${A[$SLURM_ARRAY_TASK_ID]}"
O="$I/exp88/$v"; c=${v%_*}; export DS=$f STD=pref; [ "$v" != 54E_FixedStd ] || export STD=fixed; [ -z "$TEST$CHECK" ] || { O="$I/exp88_smoke_$SLURM_ARRAY_JOB_ID/${f}_$v"; T="--test-epochs 10 --max-batches 6"; }
mkdir -p "$O"/{checkpoints,steer_exp50/eval,steer_exp50/eval_edges,steer_exp50_lr,tri,exp58,exp63,exp64/F/exp63,exp64/C/exp63,exp67,exp68b/eval,exp69/mm,exp69/mmscores,exp72,exp74,exp75/mm,exp75/av}
for x in datasets exp03_texture_redesign exp07_final_benchmark_ssl exp14_datascale exp22_mined_positives exp53 exp62; do [ -e "$I/$x" ] && [ ! -e "$O/$x" ] && ln -sn "$I/$x" "$O/$x" 2>/dev/null; done; for x in data backbones comm factorcl; do [ -e "$I/exp67/$x" ] && [ ! -e "$O/exp67/$x" ] && ln -sn "$I/exp67/$x" "$O/exp67/$x" 2>/dev/null; done
for x in "$I"/exp63/sentiment_*.npz; do ln -sn "$x" "$O/exp63/" 2>/dev/null; done; for g in F C; do for x in "$I"/exp64/$g/exp63/sentiment_*.npz; do [ -e "$x" ] && ln -sn "$x" "$O/exp64/$g/exp63/" 2>/dev/null; done; done
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$O" V1_CKPT_ROOT="$W/v1_ckpts/multibench" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True AVMNIST="$SCRATCH/data/multibench/avmnist" COMM_CODE="$W/exp62_/official/CoMM" JOBS=12
export MB_DATA_CATALOG="$JOBSCRATCH/catalog.json"; D="$SCRATCH/data/multibench"; echo "{\"humor\":{\"path\":\"$D/humor/humor.pkl\"},\"mosi\":{\"path\":\"$D/mosi/mosi_data.pkl\"},\"sarcasm\":{\"path\":\"$D/sarcasm/sarcasm.pkl\"},\"mosei_multitask\":{\"path\":\"$D/mosei_multitask/mosei_multitask_data.pkl\"}}" > "$MB_DATA_CATALOG"
S="$W/steer_v2"; m="$c@$s"; F=0; echo "run: $f $v seed $s -> $O"; Z="$S/exp88_standardisation/std88.py"; r() { echo "+ $* $(date +%T)"; python "$@" || { F=$((F+1)); echo "FAILED: $*"; }; }; in_() { ( cd "$S/$1" && shift && echo "+ $* $(date +%T)" && python "$@" ) || { F=$((F+1)); echo "FAILED: $*"; }; }
e_() { ( cd "$S/$1" && shift && echo "+ std88 $* $(date +%T)" && python "$Z" run "$@" ) || { F=$((F+1)); echo "FAILED: $*"; }; }      # an evaluation that runs the encoders
trained() { [ $F = 0 ] || { echo "FINISHED $f $v $s failures=$F (training) $(date)"; exit 1; }; echo "trained $(date)"; [ -z "$SKIP" ] || { echo "FINISHED $f $v $s failures=0 (training only)"; exit 0; }; }
only() { [ -z "$TEST" ] || { echo "FINISHED $f $v $s test failures=$F $(date)"; exit $F; }; }
[ "$f" = tri ] || export PYTHONPATH="$W/exp62_libs"; [ "$f" != mm ] || { export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; }
if [ -n "$MECH" ]; then X="$I/exp88/mech/${f}_${v}_s$s.pkl"; G=; case $v in P|A1|54E) export STD=none STEER_V2_OUT="$I";; esac      # MECH=1: mechanism of a trained model, also of the originals; MECH=fast: test on the short runs of job MSMOKE
  [ "$MECH" != fast ] || { X="$I/exp88_smoke_$MSMOKE/mech/${f}_${v}_s$s.pkl"; G=--fast; [ $STD = none ] || export STEER_V2_OUT="$I/exp88_smoke_$MSMOKE/${f}_$v"; }
  e_ exp88_standardisation mech88.py --source $f --model "$c@$s" --out "$X" $G; echo "FINISHED mech $f $v $s failures=$F $(date)"; exit $F; fi
if [ -n "$DYN" ]; then case $v in P|A1|54E) export STD=none STEER_V2_OUT="$I";; esac; e_ exp88_standardisation dyn88.py --model "$c@$s" --out "$I/exp88/dyn/${v}_s$s.npz"; echo "FINISHED dyn $v $s failures=$F $(date)"; exit $F; fi      # DYN=1: TriFeature, held-out losses at the saved epochs
if [ -n "$CHECK" ]; then e_ exp88_standardisation check88.py; echo "FINISHED check $f $STD failures=$F"; exit $F; fi
# eval50 also reads three points halfway between the centroid and a vertex, outside the 16 points. PrefStd has no statistics there (protocol: an error), so it is evaluated at the seven points of the grid. EV50=1: this step only
PT=; [ $STD != pref ] || PT="--points R U1 U2 C R-U1 R-U2 U1-U2"
if [ -n "$EV50" ]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; e_ steer_exp50 eval50.py --run "steer_exp50_${c}_s$s" --out "$O/steer_exp50/eval" --n-jobs 22 $PT; echo "FINISHED eval50 $f $v $s failures=$F $(date)"; exit $F; fi
case $f in
tri) cd "$STEER_V1_ROOT"; export OMP_NUM_THREADS=8; K="$O/checkpoints"; B="$K/steer_exp50_lr_${c}_s$s"; X=$c; [ $c != 54E ] || { X=A1; B="$K/steer_exp50_lr_A1_s$s"; }
  if [ -n "$TEST" ]; then r "$Z" train trifeature_$X --seed "$s" --until 2 --workers 20; if [ $c = 54E ]; then r "$Z" train trifeature_54E --seed "$s" --branch scratch --test-epochs 10 --workers 20; e_ exp74_heldout_losses loss74.py --source tri --models "54E@$s" --reps 1; fi; only; fi
  r "$Z" train trifeature_$X --seed "$s" --until 30 --workers 20
  if [ $c = 54E ]; then [ $F = 0 ] && r "$Z" train trifeature_54E --seed "$s" --workers 20; N="$K/steer_exp50_54E_s$s"; else [ $F = 0 ] && r "$Z" train trifeature_$X --seed "$s" --until 200 --workers 20; N="$B/snapshots/ep200"; fi; trained
  if [ $c = A1 ]; then N="$K/steer_exp50_A1_s$s"; mkdir -p "$N"; cp "$B/snapshots/ep200/"* "$B/train_log.json" "$N/" || F=$((F+1)); fi
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; n=${v}_s$s; q="$O/tri/$n"; mkdir -p "$q"; e_ exp74_heldout_losses loss74.py --source tri --models "$c@$s"; [ -f "$q/features/$n/audit.json" ] || e_ exp55_downstream extract55.py --name "$n" --ck "$N" --seed "$s" --out "$q" --workers 16
  for g in full cvlow cvrep labrep labels norm mlp cvrepmore; do r "$S/exp55_downstream/run55.py" --root "$q" --stage $g --models "$n" --n-jobs 24; done
  in_ exp69_unified_heads tri69.py --root "$q" --model "$n" --n-jobs 24; r "$S/exp75_matched_representation/tri75.py" --root "$q" --model "$n" --tag "$n" --n-jobs 23
  [ $c = P ] || [ -f "$O/steer_exp50/eval/steer_exp50_${c}_s$s.json" ] || e_ steer_exp50 eval50.py --run "steer_exp50_${c}_s$s" --out "$O/steer_exp50/eval" --n-jobs 22 $PT;;
mm) cd "$S"; B="$O/exp67"; r "$Z" train exp67_mmimdb/train67.py --exp exp58 --config "$c" --seed "$s" $T; trained; e_ exp74_heldout_losses loss74.py --source mm --models "$m"; only
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; e_ exp67_mmimdb eval67.py --model "$m" --root "$B"; e_ exp69_unified_heads eval69mm.py --model "$m" --root "$B" --out "$O/exp69/mm"; e_ exp69_unified_heads scores69mm.py --model "$m" --root "$B" --out "$O/exp69/mmscores"; e_ exp75_matched_representation mm75.py --model "$m" --root "$B" --out "$O/exp75/mm"
  for p in 0/3 1/3 2/3; do e_ exp68b_representations eval68b.py --model "$m" --part $p --root "$B" --out "$O/exp68b/eval"; done;;
av) cd "$S"; r "$Z" train exp72_avmnist/train72.py --config "$c" --seed "$s" $T; trained; python exp72_avmnist/health72.py "$O/exp72/exp58/runs/avmnist/${c}_s$s" || echo "HEALTH CHECK FAILED (reported, run kept)"; e_ exp74_heldout_losses loss74.py --source av --models "$m"; only; e_ exp72_avmnist eval72.py --model "$m"; e_ exp75_matched_representation av75.py --model "$m";;
esac
echo "FINISHED $f $v $s failures=$F $(date)"; exit $F
