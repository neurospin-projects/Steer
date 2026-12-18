#!/bin/bash
# Push everything Exp08 needs from NEUROSPIN to Jean-Zay. Run from a neurospin terminal (not from jean-zay).
#   1. V2 code          steer_v2/                       -> $JZ/icml_v2/steer_v2/
#   2. V1 snapshot      pareto_ssl/{6 .py + yaml}       -> $JZ/icml_v2/v1_snapshot/pareto_ssl/   (exactly the local code Exp07 ran)
#   3. frozen benchmark trifeature_v2_A_C (23 MB)        -> $JZ/icml_v2/icml_outputs/exp07_final_benchmark_ssl/dataset/
# Never deletes anything on Jean-Zay.
set -e
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
JZ=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2
cd "$P"
rsync -av --mkpath --exclude=__pycache__ steer_v2/ "$JZ/steer_v2/"
rsync -av --mkpath pareto_ssl/__init__.py pareto_ssl/benchmark.py pareto_ssl/datasets.py pareto_ssl/networks.py pareto_ssl/losses.py pareto_ssl/factorcl.py pareto_ssl/pareto_config.yaml "$JZ/v1_snapshot/pareto_ssl/"
rsync -av --mkpath pareto_ssl/multibench/*.py pareto_ssl/multibench/multibench_config.yaml "$JZ/v1_snapshot/pareto_ssl/multibench/"   # exp31: V1 MultiBench code (read-only copy; the data catalog is generated on Jean-Zay)
rsync -av --mkpath --exclude=__pycache__ CoMM/models CoMM/utils.py "$JZ/v1_snapshot/CoMM/"   # exp30: GMC / CoMM fusion code (read-only copy)
rsync -av --mkpath icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C "$JZ/icml_outputs/exp07_final_benchmark_ssl/dataset/"
echo "push done"
