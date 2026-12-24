#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/push_steer_exp50_work.sh
# Copies all that steer_exp50 needs (about 100 MB) to $WORK/icml_v2, because files on $SCRATCH stopped answering on 2026-12-24. Never deletes anything. An argument replaces the destination (local test).
set -e
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
if [ -n "$1" ]; then R="$1"; else W=$(ssh jeanzay 'bash -lc "echo WORK=\$WORK"' | sed -n 's/^WORK=//p' | tail -1); [ -n "$W" ] || { echo "\$WORK is not defined on Jean Zay"; exit 1; }; R="jeanzay:$W/icml_v2"; fi
T=icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C; X=icml_outputs/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200
rsync -a --mkpath --exclude=__pycache__ steer_v2/ "$R/steer_v2/"
rsync -a --mkpath pareto_ssl/__init__.py pareto_ssl/benchmark.py pareto_ssl/datasets.py pareto_ssl/networks.py pareto_ssl/losses.py pareto_ssl/factorcl.py pareto_ssl/pareto_config.yaml "$R/v1_snapshot/pareto_ssl/"
rsync -a --mkpath pareto_ssl/multibench/*.py pareto_ssl/multibench/multibench_config.yaml "$R/v1_snapshot/pareto_ssl/multibench/"
rsync -a --mkpath --exclude=__pycache__ CoMM/models CoMM/utils.py "$R/v1_snapshot/CoMM/"
rsync -a --mkpath $T/ "$R/$T/"
rsync -a --mkpath $X/ "$R/$X/"
echo "push done -> $R"
