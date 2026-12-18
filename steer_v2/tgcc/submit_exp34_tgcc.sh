#!/bin/bash
# Experiment 34 on TGCC (MOSEI multitask first, then AV-MNIST), self-gating:
#   smoke (writes SMOKE_OK only if all its tasks exit 0)
#   -> 48 specialist trainings (2 sequential per job, one training per GPU) + 18 supervised references
#   -> evaluation (downstream, objectives, diagnostics, gradients) after ALL trainings ended; tasks skip a missing checkpoint
#   cd /ccc/work/cont003/gen13800/baroudch/STEER/repo && STEER_CLUSTER=tgcc EXP34_DATE=20261219 bash steer_v2/tgcc/submit_exp34_tgcc.sh
set -e
source "$(dirname "$0")/../cluster/cluster_env.sh"
: "${EXP34_DATE:?set EXP34_DATE}"
S="$STEER_ROOT/steer_v2"; E="$S/exp34_real_specialists"; E33="$S/exp33_real_world_audit"; TRN="$S/exp31_real_world/train_mb_v2.py"
O="$STEER_V2_OUT/exp34_specialists/$EXP34_DATE"; CK="$STEER_V2_OUT/exp34_specialists/checkpoints"; T="$STEER_BASE/tasks/exp34"
mkdir -p "$O/smoke" "$T"; rm -f "$O/smoke/SMOKE_OK" "$T"/*
DSS="mosei_multitask avmnist"; SEEDS="42 43 44"
# ---------------- smoke
{
echo "python $TRN --dataset mosei_multitask --seed 42 --mode plain --routing none --fixed-lam 1,0,0 --lam-club 0.25 --ckpt-root $O/smoke/ckpt --tag _smoke --epochs 1 --max-batches 5 --no-resume"
echo "python $TRN --dataset avmnist --seed 42 --mode fixedC --routing exclusive --fixed-lam 0,1,0 --lam-club 0.25 --ckpt-root $O/smoke/ckpt --tag _smoke --epochs 1 --max-batches 5 --no-resume"
echo "python $E/supervised34.py --dataset mosei_multitask --inputs both --seed 42 --out $O/smoke/supervised --epochs 1 --max-batches 5"
echo "python $E/supervised34.py --dataset avmnist --inputs M1 --seed 42 --out $O/smoke/supervised --epochs 1 --max-batches 5"
echo "python $E/diagnostics34.py --dataset mosei_multitask --model V2_plain --seed 42 --out $O/smoke/diag --max-train 1500 --jobs 8"
echo "python $E/diagnostics34.py --dataset avmnist --model V2_matched --seed 42 --out $O/smoke/diag --max-train 1500 --jobs 8"
echo "python $E33/downstream.py --dataset avmnist --model V2_plain --seed 42 --out $O/smoke/downstream --max-train 1500 --blocks landscape,components,lowlabel --lowlabel-reps fused_fixed,h1+h2,R_fused,u1,u2 --jobs 8"
echo "python $E33/encoder_diag.py --dataset mosei_multitask --model V2_matched --seed 42 --out $O/smoke/encoder --val-batches 2 --train-batches 2 --n-rep 200 --side 4"
echo "python $E/gradients34.py --dataset avmnist --model V2_exclusive --seed 42 --out $O/smoke/gradients --n-batches 1"
echo "python $E/analyze34.py --root $O/smoke"
echo "bad=0; for f in \$JD/task_*.rc; do read c _ < \$f; [ \"\$c\" = 0 ] || bad=\$((bad+1)); done; echo \"failed smoke tasks: \$bad\"; [ \$bad = 0 ] && touch $O/smoke/SMOKE_OK && echo SMOKE_OK"
} > "$T/smoke.txt"
sm=$(bash "$S/tgcc/msub.sh" --name e34_smoke --tasks "$T/smoke.txt" --hours 3 --exp exp34 | grep -oE 'Session [0-9]+' | grep -oE '[0-9]+')
[ -n "$sm" ] || { echo "smoke submission failed"; exit 1; }; echo "smoke job $sm"
GUARD="[ -f $O/smoke/SMOKE_OK ] || { echo 'Exp34 smoke did not pass: skipping'; exit 3; };"
submit() {   # $1 name  $2 task file  $3 chunk  $4 parallel  $5 hours  $6 after
  local ids=""; rm -f "$2".part_*
  sed "s#^#$GUARD #" "$2" | split -l "$3" -d - "$2.part_"
  for f in "$2".part_*; do
    id=$(bash "$S/tgcc/msub.sh" --name "$1_${f##*_}" --tasks "$f" --parallel "$4" --hours "$5" --after "$6" --exp exp34 | grep -oE 'Session [0-9]+' | grep -oE '[0-9]+')
    ids="$ids${ids:+,}$id"
  done; echo "$ids"
}
# ---------------- trainings (MOSEI multitask first)
for ds in $DSS; do for s in $SEEDS; do
  for lam in 1,0,0 0,1,0 0,0,1; do
    echo "python $TRN --dataset $ds --seed $s --mode plain --routing none --fixed-lam $lam --lam-club 0.25 --ckpt-root $CK"
    echo "python $TRN --dataset $ds --seed $s --mode fixedC --routing exclusive --fixed-lam $lam --lam-club 0.25 --ckpt-root $CK"
  done
  for lam in 0,1,0 0,0,1; do echo "python $TRN --dataset $ds --seed $s --mode plain --routing none --fixed-lam $lam --lam-club 0 --ckpt-root $CK"; done
done; done > "$T/train.txt"
TR_IDS=$(submit e34_train "$T/train.txt" 2 1 20 "$sm"); echo "training jobs: $TR_IDS"
# ---------------- supervised references (independent of the trainings)
for ds in $DSS; do for inp in M1 M2 both; do for s in $SEEDS; do echo "python $E/supervised34.py --dataset $ds --inputs $inp --seed $s --out $O/supervised"; done; done; done > "$T/sup.txt"
SUP_IDS=$(submit e34_sup "$T/sup.txt" 3 1 12 "$sm"); echo "supervised jobs: $SUP_IDS"
# ---------------- evaluation, after ALL trainings
MODELS="B1_plain_R B1_plain_U1 B1_plain_U2 B1_plain_C B1_plain_U1_noCLUB B1_plain_U2_noCLUB B2_matched_R B2_matched_U1 B2_matched_U2 B2_matched_C V2_exclusive V2_unrestricted V1_paper"
for ds in $DSS; do
  cap=$([ $ds = avmnist ] && echo "--comp-train-cap 20000")
  for m in $MODELS; do for s in $SEEDS; do
    echo "python $E33/downstream.py --dataset $ds --model $m --seed $s --out $O/downstream --blocks landscape,components,lowlabel --lowlabel-reps fused_fixed,h1+h2,R_fused,u1,u2 --jobs 12 $cap" >> "$T/ds_$ds.txt"
    echo "python $E33/encoder_diag.py --dataset $ds --model $m --seed $s --out $O/encoder" >> "$T/enc_$ds.txt"
    echo "python $E/diagnostics34.py --dataset $ds --model $m --seed $s --out $O/diag --jobs 16" >> "$T/diag_$ds.txt"
  done; done
  for m in V2_exclusive V2_unrestricted; do for s in $SEEDS; do echo "python $E/gradients34.py --dataset $ds --model $m --seed $s --out $O/gradients" >> "$T/grad_$ds.txt"; done; done
done
for ds in $DSS; do
  echo "downstream $ds: $(submit e34_ds_$ds "$T/ds_$ds.txt" $([ $ds = mosei_multitask ] && echo 3 || echo 6) 3 24 "$TR_IDS")"
  echo "encoder $ds: $(submit e34_enc_$ds "$T/enc_$ds.txt" 8 4 20 "$TR_IDS")"
  echo "diag $ds: $(submit e34_diag_$ds "$T/diag_$ds.txt" 4 2 20 "$TR_IDS")"
  echo "gradients $ds: $(submit e34_grad_$ds "$T/grad_$ds.txt" 6 3 8 "$TR_IDS")"
done
echo "all submitted. Analysis after everything ends (on rosette after the pull, or): python $E/analyze34.py --root $O"
