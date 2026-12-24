#!/bin/bash
# Run on NEUROSPIN:  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/jeanzay/acq_steer_exp50_snapshots.sh
# Copies 8 training snapshots of Exp50 C and the final weights of Exp50 A (it kept no snapshots; it equals C before the removal starts) from Jean Zay (network weights only), then measures probes and gradient norms on the local GPU. Nothing is trained or changed. Finished parts are skipped.
P=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program; cd "$P" || exit 1; J=icml_outputs/jeanzay; O=$J/steer_exp50/acq; mkdir -p "$O"; EPS="010 020 030 040 050 100 150 200"
I=(); for e in $EPS; do I+=(--include="snapshots/ep$e/***"); done
R=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs/checkpoints; mkdir -p "$J/checkpoints/steer_exp50_A_s42" "$J/checkpoints/steer_exp50_C_s42"
rsync -az --prune-empty-dirs --include='snapshots/' "${I[@]}" --exclude='*' "$R/steer_exp50_C_s42/" "$J/checkpoints/steer_exp50_C_s42/" && rsync -az --include='*.pth' --include='config.json' --exclude='*' "$R/steer_exp50_A_s42/" "$J/checkpoints/steer_exp50_A_s42/" || { echo "copy failed"; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=3 TF_ENABLE_ONEDNN_OPTS=0; q=()
A=("A=$J/checkpoints/steer_exp50_A_s42=200"); C=(); for e in $EPS; do C+=("C=$J/checkpoints/steer_exp50_C_s42/snapshots/ep$e=$e"); done
python3 steer_v2/steer_exp50/acq50.py --out "$O" --items "${A[@]}" > "$O/log_A.txt" 2>&1 & q+=($!); python3 steer_v2/steer_exp50/acq50.py --out "$O" --items "${C[@]}" > "$O/log_C.txt" 2>&1 & q+=($!)
f=0; for i in "${q[@]}"; do wait "$i" || f=1; done; grep -h " ep " "$O"/log_*.txt; [ $f = 0 ] || { echo "a part failed:"; tail -n 5 "$O"/log_*.txt; exit 1; }
