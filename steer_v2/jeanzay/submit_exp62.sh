#!/bin/bash
# Run on JEAN ZAY:  cd $SCRATCH/icml_v2 && SEEDS="42" bash steer_v2/jeanzay/submit_exp62.sh factorcl_small | factorcl_mosei | comm_small | comm_mosei          Finished and queued runs are skipped.
cd "$SCRATCH/icml_v2" || exit 1; O=icml_outputs/exp62/runs; L=; Q=$(squeue -u "$USER" -h -o "%j")
case $1 in
  factorcl_small) T=00:40:00; for d in mosi humor sarcasm; do for m in ssl simclr sup; do L="$L factorcl:$d:$m:notebook"; done; done; L="$L factorcl:mosi:ssl:paper";;
  factorcl_mosei) T=${MOSEI_TIME:?set from the measured time}; for m in ssl simclr sup; do L="$L factorcl:mosei:$m:notebook"; done;;
  comm_small) T=${SMALL_TIME:?set from the measured time}; for d in mosi humor sarcasm; do L="$L comm:$d:x:x"; done;;
  comm_mosei) T=${MOSEI_TIME:?set from the measured time}; L="comm:mosei:x:x";;
  *) echo "factorcl_small | factorcl_mosei | comm_small | comm_mosei"; exit 1;; esac
for s in ${SEEDS:-42}; do n="e62_$1_s$s"; grep -qx "$n" <<< "$Q" && { echo "$n already queued"; continue; }; R=
  for q in $L; do IFS=: read -r c d m w <<< "$q"; k=comm_s$s; [ $c = factorcl ] && { k=factorcl_$m; [ $w = paper ] && k=${k}_paperwidth; k=${k}_s$s; }; [ -f "$O/$d/$k/DONE" ] || R="$R,$q:$s"; done; R=${R#,}; [ -n "$R" ] || { echo "$n: all finished"; continue; }
  m=$(tr -cd , <<< "$R" | wc -c); echo "$n $(RUNS="$R" sbatch --parsable --job-name="$n" --array=0-$m --time=$T --export=ALL steer_v2/jeanzay/exp62.slurm) $R" | tee -a icml_outputs/logs/exp62_jobids.txt; done
