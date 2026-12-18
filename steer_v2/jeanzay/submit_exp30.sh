#!/bin/bash
# Run ON JEAN-ZAY:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/submit_exp30.sh
set -e
cd "$SCRATCH/icml_v2"; mkdir -p icml_outputs/logs
[ -d icml_outputs/exp14_datascale/sealed_final_eval ] && { echo "sealed set must not be on Jean-Zay -- nothing submitted"; exit 1; }
[ -f v1_snapshot/CoMM/models/mmfusion.py ] || { echo "CoMM fusion code missing in v1_snapshot (push first) -- nothing submitted"; exit 1; }
source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate"
python -c "import einops" 2>/dev/null || { echo "einops missing in env_steer: run  pip install einops  inside the env, then resubmit"; exit 1; }
grep -q "def load_method" steer_v2/exp30_synthetic_comparison/eval_fixed_methods.py || { echo "code not pushed -- nothing submitted"; exit 1; }
D=$(date +%Y%m%d); E="ALL,EXP30_DATE=$D"; S=steer_v2/jeanzay/exp30_synthetic_comparison.slurm
T1=$(sbatch --parsable --job-name=v2_exp30_trainv1 --array=0-14 --export=$E,MODE=trainv1 $S)
T2=$(sbatch --parsable --job-name=v2_exp30_trainv2 --array=0-14 --export=$E,MODE=trainv2 $S)
F=$(sbatch --parsable --job-name=v2_exp30_evalfixed --array=0-17 --time=03:00:00 --dependency=afterany:$T1 --export=$E,MODE=evalfixed $S)
G=$(sbatch --parsable --job-name=v2_exp30_diag --array=0-14 --time=04:00:00 --dependency=afterany:$T2 --export=$E,MODE=diag $S)
R=$(sbatch --parsable --job-name=v2_exp30_readout --array=0-17 --time=03:00:00 --dependency=afterany:$T2 --export=$E,MODE=readout $S)
echo "exp30: trainv1 $T1 (15), trainv2 $T2 (15) -> evalfixed $F (18), diag $G (15), readout $R (18)   (dated $D)"
echo "$T1 $T2 $F $G $R $D" > icml_outputs/logs/exp30_jobids.txt
