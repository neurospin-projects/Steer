#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp56.sh        -> P, A1, 54E with seeds 43 and 44. 54E starts 20 min after its A1 and waits for the epoch-30 state. Runs already queued or finished are skipped.
set -e
cd "$SCRATCH/icml_v2"; K=icml_outputs/checkpoints
for s in 43 44; do [ -f steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz ] || { echo "mining file of seed $s is missing"; exit 1; }; done
q() { squeue -u "$USER" -h -r -o "%j %K" | grep -qx "e56 $1"; }; has() { ls icml_outputs/logs/e56_*_$1.out 2>/dev/null | xargs -r grep -l "FINISHED exp56.*failures=0" | grep -q .; }
a=; b=; for i in 0 1 3 4; do if q $i || has $i; then echo "task $i: queued or finished"; else a="$a,$i"; fi; done; for i in 2 5; do if q $i || has $i; then echo "task $i: queued or finished"; else b="$b,$i"; fi; done
[ -n "$a" ] && { J=$(sbatch --parsable --exclude=jzxh026 --array="${a#,}" --time=02:00:00 steer_v2/jeanzay/exp56.slurm); echo "exp56 P, A1: $J" | tee -a icml_outputs/logs/exp56_jobids.txt; }
[ -n "$b" ] && { J2=$(sbatch --parsable --exclude=jzxh026 --array="${b#,}" --time=02:45:00 ${J:+--dependency=after:$J+15} steer_v2/jeanzay/exp56.slurm); echo "exp56 54E: $J2" | tee -a icml_outputs/logs/exp56_jobids.txt; }
squeue -u "$USER" -n e56
