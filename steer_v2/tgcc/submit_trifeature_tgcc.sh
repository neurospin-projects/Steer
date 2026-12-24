#!/bin/bash
# Run ONCE on TGCC:  cd /ccc/work/cont003/gen13800/baroudch/STEER/repo && bash steer_v2/tgcc/submit_trifeature_tgcc.sh      (three jobs, one V100 node each; or name some: steer_exp50_A steer_exp50_B exp51bal)
# Limits: Jean Zay estimates (2 h, 20 min) x 2.5 (measured V100/H100 ratio) + 50 % and a margin. Submitting an interrupted steer_exp50 again continues from its last save (every 10 epochs).
set -e
export STEER_CLUSTER=tgcc; source "$(dirname "$0")/../cluster/cluster_env.sh"; S="$STEER_ROOT/steer_v2"; T="$STEER_BASE/tasks"; mkdir -p "$T"
for f in exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C/metadata.json exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200/metadata_train_extra.json checkpoints/exp51_full_linear5_s42/DONE checkpoints/exp48_red128_condmine_s42/DONE; do [ -f "$STEER_V2_OUT/$f" ] || { echo "missing: $f (run push_trifeature_tgcc.sh on Neurospin)"; exit 1; }; done
[ -x "$STEER_BASE/envs/steer_pip/bin/python" ] || { echo "missing environment envs/steer_pip"; exit 1; }
[ $# -gt 0 ] || set -- steer_exp50_A steer_exp50_B exp51bal
for j in "$@"; do echo "bash $S/tgcc/run_trifeature.sh $j" > "$T/$j.txt"; h=8; [ $j = exp51bal ] && h=2; bash "$S/tgcc/msub.sh" --name $j --tasks "$T/$j.txt" --hours $h --exp trifeature; done
echo "progress: tail -n 3 $STEER_LOGS/{steer_exp50_A,steer_exp50_B,exp51bal}.*/task_0.log"
