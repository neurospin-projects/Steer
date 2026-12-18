#!/bin/bash
# Run ON JEAN-ZAY ONLY AFTER the 31B decision says 31C is justified:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp31c.sh
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
grep -q "base_lr_mult" steer_v2/exp08_steer_preference/train.py || { echo "code not pushed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d); S=steer_v2/jeanzay/exp31abc.slurm
T=$(sbatch --parsable --job-name=v2_exp31c_train --array=0-5 --export=ALL,MODE=train31c,EXP_DATE=$D $S)
G=$(sbatch --parsable --job-name=v2_exp31c_diag --array=0-5 --time=04:00:00 --dependency=afterany:$T --export=ALL,MODE=diag31c,EXP_DATE=$D $S)
echo "exp31C train $T (6) -> diagnostics $G (6)   (dated $D)"; echo "$T $G $D" > icml_outputs/logs/exp31c_jobids.txt
