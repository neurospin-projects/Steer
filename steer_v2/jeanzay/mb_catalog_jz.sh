#!/bin/bash
# Prints a MultiBench data catalog (JSON) for Jean-Zay with ABSOLUTE paths under $MB_DATA_DIR (default $SCRATCH/data/multibench),
# in the format of pareto_ssl/multibench/data_catalog.json (read through $MB_DATA_CATALOG). Exits 1 if a dataset is missing.
D="${MB_DATA_DIR:-$SCRATCH/data/multibench}"
miss=0
for p in mosei/mosei_senti_data.pkl mosei_multitask/mosei_multitask_data.pkl humor/humor.pkl avmnist; do
  [ -e "$D/$p" ] || { echo "missing: $D/$p" >&2; miss=1; }
done
cat <<JSON
{"mosei": {"path": "$D/mosei/mosei_senti_data.pkl"}, "mosei_multitask": {"path": "$D/mosei_multitask/mosei_multitask_data.pkl"},
 "humor": {"path": "$D/humor/humor.pkl"}, "avmnist": {"path": "$D/avmnist"}, "mosi": {"path": "$D/mosi/mosi_data.pkl"}}
JSON
exit $miss
