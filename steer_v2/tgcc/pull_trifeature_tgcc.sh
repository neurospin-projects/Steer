#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/tgcc/pull_trifeature_tgcc.sh      -> icml_outputs/tgcc/ (evaluations, logs AND final weights, so that nothing stays on one disk only)
B="${TGCC_BASE:-/ccc/work/cont003/gen13800/baroudch/STEER}"; L=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/tgcc; mkdir -p "$L/logs" "$L/icml_outputs"
timeout 60 ssh tgcc true || { echo "CANNOT REACH TGCC: ssh -O exit tgcc; ssh tgcc (password once), then rerun"; exit 1; }
R="rsync -a --prune-empty-dirs --itemize-changes --exclude=*.tmp"
$R --include='steer_exp50_*/***' --include='exp51bal*/***' --exclude='*' "tgcc:$B/logs/" "$L/logs/" | grep -v '/$'
$R --exclude='state*' --include='steer_exp50/***' --include='exp51_shared_variance/***' --include='checkpoints/' --include='checkpoints/steer_exp50_*/***' --include='checkpoints/exp51_bal_*/***' --exclude='*' "tgcc:$B/icml_outputs/" "$L/icml_outputs/" | grep -v '/$'
echo "pulled -> $L"
