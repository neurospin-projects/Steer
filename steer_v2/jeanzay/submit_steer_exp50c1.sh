#!/bin/bash
# Run on JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50c1.sh           -> C1, seed 42, from the epoch-30 state of A1 (A1 may still be running; it is only read)
#                   ... submit_steer_exp50c1.sh refs      -> full evaluation of A1 and N1, those that have reached epoch 200
# Node jzxh026 is left out: a job froze there on 2026-12-23.
set -e
cd "$SCRATCH/icml_v2"; K=icml_outputs/checkpoints
q() { squeue -u "$USER" -h -r -o "%j %K" | grep -qx "s50c1 $1"; }
go() { echo "steer_exp50 $1: $(sbatch --parsable --exclude=jzxh026 --array="$2" --time="$3" steer_v2/jeanzay/steer_exp50c1.slurm)" | tee -a icml_outputs/logs/steer_exp50_jobids.txt; }
case "${1:-c1}" in
  c1) for f in $K/steer_exp50_lr_A1_s42/state_ep030.pt $K/steer_exp50_lr_A1_s42/snapshots/ep030/enc_m2.pth icml_outputs/steer_exp50/eval/steer_exp50_C_s42.json steer_v2/exp22_mined_positives/assets/mining9600_s42.npz; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
      q 0 && { echo "C1 is already in the queue: nothing submitted"; exit 1; }; go C1 0 01:45:00;;
  refs) n=0; i=1; for c in A1 N1; do if [ ! -f "$K/steer_exp50_lr_${c}_s42/DONE200" ]; then echo "$c has not reached epoch 200: skipped"; elif q $i; then echo "$c is already in the queue"; else go "evaluation of $c" $i 00:25:00; n=1; fi; i=$((i + 1)); done; [ $n = 1 ] || echo "nothing submitted";;
  *) echo "unknown: $1"; exit 1;;
esac
