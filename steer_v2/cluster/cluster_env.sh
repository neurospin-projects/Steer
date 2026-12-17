#!/bin/bash
# Portable infrastructure layer. Source it with STEER_CLUSTER set (tgcc | jean_zay | local); it exports ONLY paths, the
# environment activation and scheduler names. Experimental hyper-parameters never live here.
#   STEER_CLUSTER=tgcc source steer_v2/cluster/cluster_env.sh
# Every variable can be pre-set by the caller to override the cluster default.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${STEER_CLUSTER:?set STEER_CLUSTER=tgcc|jean_zay|local}" in
  tgcc|jean_zay|local) source "$_here/${STEER_CLUSTER}.env" ;;
  *) echo "unknown STEER_CLUSTER=$STEER_CLUSTER" >&2; return 1 2>/dev/null || exit 1 ;;
esac
export STEER_CLUSTER STEER_BASE STEER_MODULES STEER_PROJECT STEER_GPU_PARTITION STEER_CPU_PARTITION STEER_GPU_DIRECTIVE STEER_LAUNCH STEER_ENV_KIND STEER_ROOT STEER_V1_ROOT STEER_V2_OUT MB_DATA_DIR V1_CKPT_ROOT STEER_TMP STEER_LOGS STEER_ENV_ACTIVATE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$STEER_TMP" PIP_CACHE_DIR="$STEER_TMP/pip_cache" XDG_CACHE_HOME="$STEER_TMP/cache" MPLCONFIGDIR="$STEER_TMP/mpl"
mkdir -p "$STEER_TMP" "$STEER_LOGS" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" 2>/dev/null
# the MultiBench catalog the V1 loaders read ($MB_DATA_CATALOG), generated per process from $MB_DATA_DIR
steer_catalog() {
  export MB_DATA_CATALOG="$STEER_TMP/mb_catalog_${1:-$$}.json"
  bash "$STEER_ROOT/steer_v2/jeanzay/mb_catalog_jz.sh" > "$MB_DATA_CATALOG"
}
steer_activate() { eval "$STEER_ENV_ACTIVATE"; }
