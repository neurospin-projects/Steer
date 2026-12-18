#!/bin/bash
# Run ON JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp31ab.sh     (31A + 31B: inference only, no training)
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
grep -q "def mlp_probe" steer_v2/exp31a_quality_audit/quality_audit.py && grep -q "def term_values" steer_v2/exp31b_gradient_interaction/gradient_interaction.py \
  || { echo "code not pushed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d); S=steer_v2/jeanzay/exp31abc.slurm
A=$(sbatch --parsable --job-name=v2_exp31a --array=0-26 --export=ALL,MODE=quality,EXP_DATE=$D $S)
B=$(sbatch --parsable --job-name=v2_exp31b --array=0-8 --time=06:00:00 --export=ALL,MODE=grad,EXP_DATE=$D $S)
echo "exp31A $A (27), exp31B $B (9)   (dated $D)"; echo "$A $B $D" > icml_outputs/logs/exp31ab_jobids.txt
