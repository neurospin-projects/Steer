#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp5358.sh stageA | stageB | exp58 | baselines          Finished runs are skipped.
#   stageB needs the validated references:  REF_humor=<run folder> REF_mosei_multitask=<run folder> SAMPLING=controlled bash ... stageB
# Other seeds, one dataset: SEED=43 DATASETS=humor bash ... exp58 (then baselines)
set -e
cd "$SCRATCH/icml_v2"; O="$SCRATCH/icml_v2/icml_outputs"
case $1 in
  stageA) n=e53a; L="exp53:humor:shared:standard exp53:humor:shared:controlled exp53:mosei_multitask:shared:standard exp53:mosei_multitask:shared:controlled";;
  stageB) n=e53b; L=; for d in humor mosei_multitask; do r="REF_$d"; [ -n "${!r}" ] || continue; [ -f "${!r}/proj_r1.pth" ] || { echo "no reference in ${!r}"; exit 1; }; for c in vision text joint; do L="$L exp53:$d:$c:${SAMPLING:?}"; done; done;;
  exp58) n=e58; L=; for d in humor mosei_multitask; do for c in P A1 54E; do L="$L exp58:$d:$c:controlled"; done; done;;
  baselines) n=e58b; L=; for d in humor mosei_multitask; do for c in FactorCL CoMM SimCLR; do L="$L exp58:$d:$c:controlled"; done; done;;
  *) echo "stageA | stageB | exp58 | baselines"; exit 1;; esac
[ "${SEED:-42}" = 42 ] || n=${n}_s$SEED; [ -z "$DATASETS" ] || n=${n}_${DATASETS:0:2}
squeue -u "$USER" -h -n $n | grep -q . && { echo "$n is already queued"; exit 1; }
for d in ${DATASETS:-humor mosei_multitask}; do R=; for q in $L; do IFS=: read -r x e c s <<< "$q"; [ $e = $d ] || continue; k=$c; [ $c = shared ] && k=${c}_$s; [ -f "$O/$x/runs/$d/${k}_s${SEED:-42}/DONE" ] && { echo "finished: $q"; continue; }; R="$R,$q"; done; R=${R#,}; [ -n "$R" ] || continue; m=$(tr -cd , <<< "$R" | wc -c)
  T=01:30:00; [ $d = mosei_multitask ] && T=${MOSEI_TIME:-05:00:00}
  RUNS="$R" sbatch --parsable --exclude=jzxh026 --job-name=$n --array=0-$m --time=$T --export=ALL steer_v2/jeanzay/exp5358.slurm | sed "s/^/$n $d: /" | tee -a "$O/logs/exp5358_jobids.txt"; done; squeue -u "$USER" -n $n
