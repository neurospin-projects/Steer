#!/bin/bash
# all tables and figures from the pulled scores
cd "$(dirname "$0")"; P=../../general_env/bin/python; export OMP_NUM_THREADS=3 PYTHONWARNINGS=ignore; L=${LOGD:-/tmp}; mkdir -p tables/diag tables/json figures
(for s in tri mm:general mm av; do echo $s; done | xargs -P 4 -I{} sh -c "$P cons78.py {} > $L/cons_{}.txt 2>&1 || echo FAILED cons {}") &
(cd ../exp75_matched_representation && for s in tri mm:general mm av; do echo $s; done | xargs -P 4 -I{} sh -c "$P matched75.py {} > $L/m75_{}.txt 2>&1 || echo FAILED matched {}"; $P tables75.py) &
(M=54E,A1,54B; for e in E70 E71; do [ -f ../../icml_outputs/exp7071/tri/${e}_s44/cells/full_${e}_s44.npz ] && M=$M,$e; done; DIAG_MODELS=$M DIAG_OUT=$PWD/tables/diag $P ../exp76_trifeature_vertices/diag76.py > $L/diag.txt 2>&1 || echo FAILED diag) &
wait; $P tables78.py && $P fig78.py > $L/fig.txt 2>&1 || echo FAILED tables or figures
