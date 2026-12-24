#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/acq_steer_exp50_snapshots.sh
# Copies 8 training snapshots of Exp50 A and of Exp50 C from Jean Zay (network weights only), then measures probes and gradient norms on the local GPU. Nothing is trained or changed. Finished parts are skipped.
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program; cd "$P" || exit 1; J=icml_outputs/jeanzay; O=$J/steer_exp50/acq; mkdir -p "$O"; EPS="010 020 030 040 050 100 150 200"
I=(); for e in $EPS; do I+=(--include="snapshots/ep$e/***"); done
for r in A C; do mkdir -p "$J/checkpoints/steer_exp50_${r}_s42"; rsync -az --prune-empty-dirs --exclude='state.*' --include='snapshots/' "${I[@]}" --exclude='*' "jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/checkpoints/steer_exp50_${r}_s42/" "$J/checkpoints/steer_exp50_${r}_s42/" || { echo "copy failed"; exit 1; }; done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=3 TF_ENABLE_ONEDNN_OPTS=0; q=()
for r in A C; do python3 steer_v2/steer_exp50/acq50.py --out "$O" --items $(for e in $EPS; do echo "$r=$J/checkpoints/steer_exp50_${r}_s42/snapshots/ep$e=$e"; done) > "$O/log_$r.txt" 2>&1 & q+=($!); done
f=0; for i in "${q[@]}"; do wait "$i" || f=1; done; grep -h " ep " "$O"/log_*.txt; [ $f = 0 ] || { echo "a part failed:"; tail -n 5 "$O"/log_*.txt; exit 1; }
