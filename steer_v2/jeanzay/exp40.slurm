#!/bin/bash
# STEER V2 Experiments 40 (optimised trainer + Exp39 CLUB variants on Trifeature) and 41 (cross-modal residual). Trifeature only.
#   MODE=smoke  : verify40 (init + trained exp27 D + intermediate exp38 noresid ep100), dry runs of every new config, evalfast on one,
#                 diag41 / theory41; prints "SMOKE OK"
#   MODE=equiv  : short matched trajectories (array over exp40_tasks/equiv.txt); MODE=equivgate: equiv40.py (exit 1 = FAIL)
#   MODE=train  : main grid, 2 trainings per GPU (array over exp40_tasks/train.txt)
#   MODE=byrun TF=<i>.txt : evaluations of train line i;  MODE=ref : reused references + Exp41 diagnostics
#   MODE=bench  : 1 / 2 / 3 concurrent short trainings with nvidia-smi sampling (throughput benchmark on the allocated H100)
#SBATCH --job-name=v2_exp40
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH -A miu@h100
#SBATCH --output=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/logs/%x_%A_%a.err
set -e
module purge
export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
cd "$STEER_V1_ROOT"
S="$SCRATCH/icml_v2/steer_v2"; E08="$S/exp08_steer_preference"; E36="$S/exp36_critic_annealing"; E40="$S/exp40_fast_club"; E41="$S/exp41_cross_residual"
O="$STEER_V2_OUT/exp40_41/${EXP40_DATE:?set EXP40_DATE}"; CK="$STEER_V2_OUT/checkpoints"
XD="$STEER_V2_OUT/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200"
export E08 E36 E40 E41 O CK XD
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader          # section 26: record the actual GPU of every job
case "$MODE" in
  smoke)
    X="$O/smoke"; mkdir -p "$X"
    python "$E40/verify40.py" --sections equiv,routing,exp41,timing --out "$X/verify40_init.json"
    python "$E40/verify40.py" --sections equiv,routing --ckpt "$CK/exp27_cond_d9600unifullexcl_s42" --which final --out "$X/verify40_trained.json"
    python "$E40/verify40.py" --sections equiv --ckpt "$CK/exp38_cond_noresid_s42" --which ep100 --out "$X/verify40_mid.json"
    SH="--dry-run --placement all --epochs 2 --cwes --extra-train $XD --samples-per-epoch 512 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --routing exclusive --group-backward --fast-club --pref-chunk 5 --seed 42"
    python "$E08/train.py" --exp exp40 $SH --arm cond --schedule palora --lam-club 0.25 --club-ramp progressive --club-cap 0.5 --critic-steps 5 --variant smokeFK
    python "$E08/train.py" --exp exp40 $SH --arm cond --schedule palora --lam-club 0.25 --club-weight global --club-route nobase --club-ramp progressive --critic-warmup off --variant smokeGNB
    python "$E08/train.py" --exp exp40 $SH --arm fixed --lam C --lam-club 0.25 --club-ramp progressive --club-cap 0.5 --variant smokeX
    python "$E08/train.py" --exp exp41 $SH --arm cond --schedule palora --lam-club 0 --xres-schedule progressive --xres-shuffle --variant smokeG
    python "$E08/train.py" --exp exp41 $SH --arm fixed --lam C --lam-club 0 --xres-schedule immediate --variant smokeH
    python "$E40/evalfast.py" --run exp41_cond_smokeG_s42 --which final --small --out "$X/eval"
    python "$E40/evalfast.py" --run exp40_cond_smokeFK_s42 --which ep000 --small --no-extra --out "$X/eval"
    python "$E36/critic36.py" --source trifeature --run exp40_cond_smokeFK_s42 --which final --out "$X/critic" --small
    python "$E41/diag41_exp37.py" --teacher "$CK/exp29_off_unifull_C_s42" --small --out "$X/diag41_exp37.json"
    python "$E41/theory41.py" --out "$X/theory41.json"
    rm -rf "$CK"/exp40_*smoke* "$CK"/exp41_*smoke*
    echo "SMOKE OK" ;;
  equivgate) python "$E40/equiv40.py" --ck "$CK" --eval "$O/equiv" --out "$O/equiv40.json" ;;
  equivgate2) python "$E40/equiv40.py" --ck "$CK" --eval "$O/equiv" --floor perturb --out "$O/equiv40_perturb.json" ;;
  bench)
    B="--exp exp40 --dry-run --placement all --epochs 2 --cwes --extra-train $XD --samples-per-epoch 2400 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --routing exclusive --arm cond --schedule palora --lam-club 0.25 --group-backward --fast-club --pref-chunk 5"
    mkdir -p "$O/bench"
    for k in 1 2 3; do
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 1000 > "$O/bench/util_$k.csv" & SMI=$!
      P=""; for j in $(seq 1 $k); do /usr/bin/time -f "RSS %M KB CPU %P WALL %e" python "$E08/train.py" $B --variant bench${k}x$j --seed $((41 + j)) > "$O/bench/run_${k}_$j.log" 2>&1 & P="$P $!"; done
      wait $P; kill $SMI
    done
    rm -rf "$CK"/exp40_cond_bench* ;;
  equiv|equivp|train|ref|byrun)
    F="$S/jeanzay/exp40_tasks/$MODE.txt"; [ "$MODE" = byrun ] && F="$S/jeanzay/exp40_tasks/byrun/${TF:?set TF}"
    cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$F"); [ -n "$cmd" ] || { echo "no task $SLURM_ARRAY_TASK_ID"; exit 0; }
    echo "$cmd"; eval "$cmd" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
