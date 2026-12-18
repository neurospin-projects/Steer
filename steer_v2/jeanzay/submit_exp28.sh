#!/bin/bash
# Run ON JEAN-ZAY (login node):  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp28.sh
# Exp28 (inference only): 12 diagnostic jobs (A, B, C, D x 3 seeds) + the missing Exp27 probe (C s44 final).
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "the sealed final evaluation set must not be on Jean-Zay -- nothing submitted"; exit 1; }
for n in exp14_cond_d9600 exp27_cond_d9600excl exp27_cond_d9600unifull exp27_cond_d9600unifullexcl; do
  for s in 42 43 44; do
    [ -f "icml_outputs/checkpoints/${n}_s$s/cwes_enc_m1.pth" ] && [ -f "icml_outputs/checkpoints/${n}_s$s/ref_cwes.pt" ] || { echo "missing ${n}_s$s cwes checkpoint -- nothing submitted"; exit 1; }
  done
done
grep -q 'def decoder_info' steer_v2/exp28_steer_v2_reference/simplex_diagnostics.py 2>/dev/null || { echo "code not pushed (no exp28) -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d)
# 1. the missing Exp27 probe: C (exp27_cond_d9600unifull) s44 final = array task 22 of the Exp27 probe array
M=$(sbatch --parsable --job-name=v2_exp27_probe_fix --array=22 --time=03:00:00 --export=ALL,MODE=probe,EXP27_DATE=20261214 steer_v2/jeanzay/exp27_exclusive_routing.slurm)
# 2. Exp28 diagnostics
T=$(sbatch --parsable --job-name=v2_exp28_diag --array=0-11 --export=ALL,MODE=diag,EXP28_DATE=$D steer_v2/jeanzay/exp28_reference_diagnostics.slurm)
echo "exp27 missing probe: $M   exp28 diagnostics: $T (12)   (outputs dated $D)"
echo "$M $T $D" > icml_outputs/logs/exp28_jobids.txt
