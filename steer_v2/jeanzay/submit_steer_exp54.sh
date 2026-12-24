#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp54.sh       -> 54E, 54B (seed 42, from the epoch-30 state of A1) and the edge evaluation of A1
#                   ... submit_steer_exp54.sh c1       -> edge evaluation of C1, once C1 is finished
set -e
cd "$SCRATCH/icml_v2"; K=icml_outputs/checkpoints
q() { squeue -u "$USER" -h -r -o "%j %K" | grep -qx "s54 $1"; }
go() { echo "steer_exp54 $1: $(sbatch --parsable --exclude=jzxh026 --array="$2" --time="$3" steer_v2/jeanzay/steer_exp54.slurm)" | tee -a icml_outputs/logs/steer_exp50_jobids.txt; }
case "${1:-train}" in
  train) for f in $K/steer_exp50_lr_A1_s42/state_ep030.pt $K/steer_exp50_lr_A1_s42/snapshots/ep030/enc_m2.pth steer_v2/exp22_mined_positives/assets/mining9600_s42.npz; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
         if q 0 || q 1; then echo "already in the queue: nothing submitted"; exit 1; fi; go "54E, 54B" 0-1 02:30:00
         if [ -f $K/steer_exp50_A1_s42/DONE ]; then go "edges of A1" 2 00:20:00; else echo "A1 has no final evaluation yet: edges of A1 not submitted"; fi;;
  c1) [ -f $K/steer_exp50_C1_s42/DONE ] || { echo "C1 is not finished"; exit 1; }; go "edges of C1" 3 00:20:00;;
  *) echo "unknown: $1"; exit 1;;
esac
