#!/bin/bash
# Run on JEAN ZAY:  cd $SCRATCH/icml_v2 && SEEDS="42" bash steer_v2/jeanzay/submit_exp64.sh small | mosei          Families C and F, configurations SimCLR P A1 54E. Finished and queued runs are skipped; an interrupted run continues.
cd "$SCRATCH/icml_v2" || exit 1; Q=$(squeue -u "$USER" -h -o "%j")
case $1 in small) DS="mosi sarcasm humor";; mosei) DS=mosei_multitask;; *) echo "small | mosei"; exit 1;; esac
for s in ${SEEDS:-42}; do for g in steer plain; do
  C="A1 54E"; T=02:15:00; [ $1 = mosei ] && T=05:30:00; [ $g = plain ] && { C="SimCLR P"; T=00:50:00; [ $1 = mosei ] && T=03:00:00; }
  n=e64_$1_${g}_s$s; grep -qx "$n" <<< "$Q" && { echo "$n already queued"; continue; }; R=
  for f in C F; do for d in $DS; do for c in $C; do [ -f "icml_outputs/exp64/$f/exp58/runs/$d/${c}_s$s/DONE" ] || R="$R,$f:$d:$c:$s"; done; done; done; R=${R#,}; [ -n "$R" ] || { echo "$n: all finished"; continue; }
  m=$(tr -cd , <<< "$R" | wc -c); echo "$n $(RUNS="$R" sbatch --parsable --job-name="$n" --array=0-$m --time=$T --export=ALL steer_v2/jeanzay/exp64.slurm) $R" | tee -a icml_outputs/logs/exp64_jobids.txt; done; done
