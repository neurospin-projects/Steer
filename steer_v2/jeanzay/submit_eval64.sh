#!/bin/bash
# Run on JEAN ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_eval64.sh       One evaluation array per training array of exp64_jobids.txt; task i waits only for training task i. Arrays already submitted are skipped.
cd "$SCRATCH/icml_v2" || exit 1; J=icml_outputs/logs/eval64_jobids.txt; touch $J
while read -r n id r; do
  grep -q "^ev_$n " $J && continue; m=$(tr -cd , <<< "$r" | wc -c); T=01:00:00; [[ $n = *mosei* ]] && T=04:00:00
  dep=; squeue -h -j "$id" 2>/dev/null | grep -q . && dep="--dependency=aftercorr:$id"
  echo "ev_$n $(RUNS="$r" sbatch --parsable $dep --kill-on-invalid-dep=yes --job-name="ev_$n" --array=0-$m --time=$T --export=ALL steer_v2/jeanzay/eval64.slurm) $r" | tee -a $J | cut -c1-90; done < icml_outputs/logs/exp64_jobids.txt
