#!/bin/bash
# Run on JEAN-ZAY after the smoke passed:  cd $SCRATCH/icml_v2 && EXP33_DATE=<date> bash steer_v2/jeanzay/submit_exp33.sh
set -e
cd "$SCRATCH/icml_v2"
: "${EXP33_DATE:?set EXP33_DATE}"
S=steer_v2/jeanzay/exp33.slurm
N=$(($(wc -l < steer_v2/jeanzay/exp33_jobs.txt) - 1)); NP=$(($(wc -l < steer_v2/jeanzay/exp33_protocol_jobs.txt) - 1))
NR=$(($(grep -cE " V2_(exclusive|unrestricted) " steer_v2/jeanzay/exp33_jobs.txt) - 1))
a=$(sbatch --parsable --array=0-$N%24 --export=ALL,MODE=downstream,EXP33_DATE=$EXP33_DATE $S)
b=$(sbatch --parsable --array=0-$N%24 --time=06:00:00 --export=ALL,MODE=encoder,EXP33_DATE=$EXP33_DATE $S)
c=$(sbatch --parsable --array=0-$NR --time=02:00:00 --export=ALL,MODE=routing,EXP33_DATE=$EXP33_DATE $S)
d=$(sbatch --parsable --array=0-$NP%24 --time=06:00:00 --export=ALL,MODE=protocol,EXP33_DATE=$EXP33_DATE $S)
echo "downstream $a | encoder $b | routing $c | protocol $d" | tee -a icml_outputs/logs/exp33_jobids.txt
