#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && TR=<training array job id> EXP39_DATE=<date> bash steer_v2/jeanzay/submit_exp39_evals.sh
# Per-model evaluations: the evaluations of training task i depend ONLY on task TR_i (afterany), so every model is evaluated as
# soon as its own training ends. Tasks already finished (no longer in the queue) get no dependency and start now; reused
# references (byrun/ref_*) never wait.
set -e
cd "$SCRATCH/icml_v2"; : "${EXP39_DATE:?set EXP39_DATE}" "${TR:?set TR}"
S=steer_v2/jeanzay/exp39.slurm; B=steer_v2/jeanzay/exp39_tasks/byrun
sub() {   # file time dependency
  local n=$(( $(wc -l < "$B/$1") - 1 ))
  sbatch --parsable ${3:+--dependency=$3} --array=0-$n --time=$2 --job-name=v2_exp39e --export=ALL,MODE=byrun,TF=$1,EXP39_DATE=$EXP39_DATE $S
}
log=icml_outputs/logs/exp39_jobids.txt; echo "evals for train $TR:" >> $log
for f in $(ls $B | sed 's/_\(short\|ds\)\.txt$//' | sort -u); do
  dep=""
  if [ "$f" != ref ] && squeue -h -j "${TR}_${f}" 2>/dev/null | grep -q .; then dep="afterany:${TR}_${f}"; fi
  [ -f "$B/${f}_short.txt" ] && echo "$f short $(sub ${f}_short.txt 06:00:00 "$dep") ${dep:-now}" | tee -a $log
  [ -f "$B/${f}_ds.txt" ] && echo "$f ds $(sub ${f}_ds.txt 20:00:00 "$dep") ${dep:-now}" | tee -a $log
done
