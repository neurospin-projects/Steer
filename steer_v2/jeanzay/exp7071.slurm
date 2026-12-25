#!/bin/bash
# Exp70 (removal through the adapters only) and Exp71 (through the heads only). MODE = check | train | eval | reps. RUNS = "tri|mm:70|71:seed,…", one per array index; reps: "mm:70|71:seed:part"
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
export STEER_V1_ROOT="$W/v1_snapshot" STEER_V2_OUT="$W/icml_outputs" V1_CKPT_ROOT="$W/v1_ckpts/multibench" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -ra A <<< "$RUNS"; IFS=: read -r d e s part <<< "${A[$SLURM_ARRAY_TASK_ID]}"; S="$W/steer_v2"; O="$W/icml_outputs"; F=0; echo "run: $MODE $d Exp$e seed $s $part"
mmenv() { export PYTHONPATH="$W/exp67_libs:$W/exp62_libs" OFFICIAL_CODE="$JOBSCRATCH/official"; cp -r "$W/exp62_/official" "$OFFICIAL_CODE"; }
if [ "$MODE" = check ]; then                                          # gradients, then the trainers up to the first updates with the arguments of the real runs
  python "$S/exp70_adapter_removal/verify7071.py" || F=1; mmenv; python "$S/exp71_head_removal/verify71mm.py" || F=1
  export SMOKE_OUT="$O/exp7071_smoke_$SLURM_JOB_ID"; for x in 70 71; do ( cd "$S"; if [ $x = 70 ]; then python exp70_adapter_removal/train70.py --data mmimdb --seed 42 --test-epochs 10 --max-batches 6; else python exp71_head_removal/train71mm.py --seed 42 --test-epochs 10 --max-batches 6; fi ) || F=1; done
elif [ "$MODE" = train ]; then
  if [ "$d" = tri ]; then cd "$STEER_V1_ROOT"; export OMP_NUM_THREADS=8
    python "$S/exp70_adapter_removal/verify7071.py" || { echo "gradient checks failed"; exit 1; }
    if [ "$e" = 70 ]; then python "$S/exp70_adapter_removal/train70.py" --data trifeature --seed "$s" --workers 20; else python "$S/exp71_head_removal/train71.py" --to heads --seed "$s" --workers 20; fi || F=1
  else mmenv; cd "$S"; python exp71_head_removal/verify71mm.py || { echo "gradient checks failed"; exit 1; }
    if [ "$e" = 70 ]; then python exp70_adapter_removal/train70.py --data mmimdb --seed "$s"; else python exp71_head_removal/train71mm.py --seed "$s"; fi || F=1; fi
elif [ "$MODE" = eval ] && [ "$d" = tri ]; then n=E${e}_s$s; D="$O/exp7071/tri/$n"; mkdir -p "$D"; K="$O/checkpoints/steer_exp50_$([ "$e" = 70 ] && echo iso_54E || echo h71heads_54B)_s$s"; X="$O/steer_exp50"
  [ -f "$D/features/$n/audit.json" ] || python "$S/exp55_downstream/extract55.py" --name "$n" --ck "$K" --seed "$s" --out "$D" --workers 16 || exit 1
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; for g in full cvlow cvrep labrep labels norm mlp cvrepmore; do python "$S/exp55_downstream/run55.py" --root "$D" --stage $g --models "$n" --n-jobs 24 || F=1; done
  ( cd "$S/exp69_unified_heads" && python tri69.py --root "$D" --model "$n" --n-jobs 24 ) || F=1; ( cd "$S/exp74_heldout_losses" && python loss74.py --source tri --models "E$e@$s" ) || F=1
  [ -f "$X/eval/$(basename "$K").json" ] || python "$S/steer_exp50/eval50.py" --run "$(basename "$K")" --out "$X/eval" --n-jobs 22 || F=1
elif [ "$MODE" = eval ]; then mmenv; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; m="54E_$([ "$e" = 70 ] && echo iso || echo h71)@$s"; r="$O/exp$e"
  ( cd "$S/exp67_mmimdb" && python eval67.py --model "$m" --root "$r" ) || F=1; ( cd "$S/exp69_unified_heads" && python eval69mm.py --model "$m" --root "$r" --out "$O/exp69/mm" && python scores69mm.py --model "$m" --root "$r" --out "$O/exp69/mmscores" ) || F=1
  ( cd "$S/exp75_matched_representation" && python mm75.py --model "$m" --root "$r" --out "$O/exp75/mm" ) || F=1; ( cd "$S/exp74_heldout_losses" && python loss74.py --source mm --models "$m" ) || F=1
elif [ "$MODE" = swap ]; then [ "$d" = mm ] && mmenv; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python "$S/exp77_base_adapter_exchange/swap77.py" --data "$d" --seed "$s" --n-jobs 22 || F=1      # exchange test, existing checkpoints
elif [ "$MODE" = rank ] || [ "$MODE" = aveh ]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 AVMNIST="$SCRATCH/data/multibench/avmnist"; if [ "$d" = mm ]; then mmenv; else export PYTHONPATH="$W/exp62_libs" COMM_CODE="$W/exp62_/official/CoMM"; fi      # several models of one dataset: "mm:A1+54E:42+43"
  for x in ${e//+/ }; do for y in ${s//+/ }; do if [ "$MODE" = rank ]; then python "$S/exp78_consolidation/rank78.py" --data "$d" --model "$x@$y" || F=1; else ( cd "$S/exp75_matched_representation" && mkdir -p "$O/exp75/av" && python av75.py --model "$x@$y" ) || F=1; fi; done; done
elif [ "$MODE" = trieh ]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # "tri:A1+54E:42+43"
  for x in ${e//+/ }; do for y in ${s//+/ }; do n=${x}_s$y; m=$n; case "$x" in E7*) r="$O/exp7071/tri/$n";; *) r="$O/exp56/$n"; [ "$y" = 42 ] && { r="$O/exp69/tri_root"; m=$x; };; esac; python "$S/exp75_matched_representation/tri75.py" --root "$r" --model "$m" --tag "$n" --n-jobs 23 || F=1; done; done
elif [ "$MODE" = reps ]; then mmenv; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; m="54E_$([ "$e" = 70 ] && echo iso || echo h71)@$s"; cd "$S/exp68b_representations"; python eval68b.py --model "$m" --part "$part" --root "$O/exp$e" --out "$O/exp68b/eval" || F=1; fi
echo "FINISHED exp$e $MODE $d seed $s $part failures=$F $(date)"; exit $F
