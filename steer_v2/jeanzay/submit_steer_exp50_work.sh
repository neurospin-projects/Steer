#!/bin/bash
# Run on JEAN-ZAY:  cd $WORK/icml_v2 && bash steer_v2/jeanzay/submit_steer_exp50_work.sh      (A control, B with removal; code, data, environment and results on $WORK, nothing on $SCRATCH)
set -e
export STEER_ROOT="$WORK/icml_v2" STEER_ENV="$WORK/env_steer"
cd "$STEER_ROOT"; L="$STEER_ROOT/icml_outputs/logs"; mkdir -p "$L"
for f in icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C/metadata.json icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200/metadata_train_extra.json steer_v2/exp22_mined_positives/assets/mining9600_s42.npz; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
timeout 180 "$STEER_ENV/bin/python" -c "import torch, torchvision, sklearn; print('environment OK, torch', torch.__version__)" || { echo "the environment does not load: STEER_ENV=\$WORK/env_steer bash steer_v2/jeanzay/build_env_steer.sh"; exit 1; }
j=$(sbatch --parsable --output="$L/%x_%A_%a.out" --error="$L/%x_%A_%a.err" steer_v2/jeanzay/steer_exp50.slurm)
echo "steer_exp50 (WORK) job $j" | tee -a "$L/steer_exp50_jobids.txt"
