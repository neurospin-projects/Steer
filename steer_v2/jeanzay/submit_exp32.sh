#!/bin/bash
# Run ON JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp32.sh      (inference / gradients only)
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
grep -q "def scaled" steer_v2/exp32_adapter_strength_and_interference/adapter_strength.py || { echo "code not pushed -- nothing submitted"; exit 1; }
for s in 42 43 44; do for f in best_enc_m1.pth cwes_enc_m1.pth enc_m1.pth; do   # final weights carry no prefix
  [ -f "icml_outputs/checkpoints/exp27_cond_d9600unifullexcl_s$s/$f" ] || { echo "missing D s$s $f -- nothing submitted"; exit 1; }; done; done
D=$(date +%Y%m%d); S=steer_v2/jeanzay/exp32.slurm
A=$(sbatch --parsable --job-name=v2_exp32_a --array=0-2 --export=ALL,MODE=strength,EXP_DATE=$D $S)
B=$(sbatch --parsable --job-name=v2_exp32_b --array=0-2 --time=10:00:00 --export=ALL,MODE=grad,EXP_DATE=$D $S)
echo "exp32: Part A $A (3), Part B $B (3)   (dated $D)"; echo "$A $B $D" > icml_outputs/logs/exp32_jobids.txt
