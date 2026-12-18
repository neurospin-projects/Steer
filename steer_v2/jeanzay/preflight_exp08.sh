#!/bin/bash
# Exp08 READ-ONLY preflight on Jean-Zay (login node or inside a job). Writes nothing, launches nothing.
#   cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/preflight_exp08.sh
V2="$SCRATCH/icml_v2"
V1="$V2/v1_snapshot"
ENV="${STEER_ENV:-$SCRATCH/env_steer}"
DATA="$V2/icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C"
export STEER_V1_ROOT="$V1" STEER_V2_OUT="$V2/icml_outputs"
FAIL=0
ok()  { echo "  OK    $*"; }
bad() { echo "  FAIL  $*"; FAIL=1; }
echo "== 1. layout"
[ -f "$V2/steer_v2/exp08_steer_preference/train.py" ] && ok "exp08 code" || bad "steer_v2/exp08_steer_preference not synced"
[ -f "$V2/steer_v2/exp07_final_benchmark/probe_encoders.py" ] && ok "exp07 probe code" || bad "exp07 code missing"
[ -f "$ENV/bin/activate" ] && ok "env $ENV" || bad "missing env $ENV"
echo "== 2. V1 snapshot == local code that ran Exp07 (sha256)"
(cd "$V1/pareto_ssl" && sha256sum -c "$V2/steer_v2/jeanzay/exp08_v1_snapshot.sha256") || bad "V1 snapshot differs from local"
echo "== 3. dataset trifeature_v2_A_C (local: metadata f4b0a13d6884aa98, heldout 9c70ed5616038c6a, 5800 + 5800 png)"
S1=$(sha256sum "$DATA/metadata.json" 2>/dev/null | cut -c1-16); S2=$(sha256sum "$DATA/metadata_heldout.json" 2>/dev/null | cut -c1-16)
[ "$S1" = f4b0a13d6884aa98 ] && ok "metadata.json $S1" || bad "metadata.json '$S1'"
[ "$S2" = 9c70ed5616038c6a ] && ok "metadata_heldout.json $S2" || bad "metadata_heldout.json '$S2'"
for d in M1_shape_R_U1 M2_texture_R_U2; do N=$(ls "$DATA/$d" 2>/dev/null | wc -l); [ "$N" = 5800 ] && ok "$d $N" || bad "$d has $N"; done
echo "== 4. imports, paths, CPU forward check"
export PYTHONNOUSERSITE=1   # never let ~/.local site-packages leak into the venv
source "$ENV/bin/activate"; cd "$V2"
python - <<'PY' || FAIL=1
import os, sys
sys.path.insert(0, "steer_v2/exp08_steer_preference")
import torch, sklearn
import common, train, probe, analyze_budget
from lib.paths import ICML
print(f"  OK    torch {torch.__version__}  sklearn {sklearn.__version__}  cuda visible: {torch.cuda.is_available()}")
print(f"  OK    V1 from {common.V1_ROOT}\n  OK    outputs -> {ICML}\n  OK    data {common.DATA}")
assert os.path.exists(os.path.join(common.DATA, "metadata.json"))
try:
    import pandas, matplotlib; print(f"  OK    pandas {pandas.__version__} matplotlib {matplotlib.__version__} (summary can run here)")
except ImportError as e:
    print(f"  WARN  {e}: summary job will fail; run analyze_budget.py locally after pulling (see pull_exp08.sh)")
PY
echo "== 5. tiny CPU forward/backward (login nodes may kill it for memory: WARN only, not blocking)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python - <<'PY' || echo "  WARN  forward check did not finish on this node (memory limit); it runs in every GPU job anyway"
import sys
sys.path.insert(0, "steer_v2/exp08_steer_preference")
import torch
torch.set_num_threads(1)
import common, train
m = common.build("cond", "cpu")
x = torch.randn(2, 3, 224, 224)
l, _ = train.objective(m, [(x, x), (x, x)], [common.PREFS["C"]], False, "cpu")
l.backward(); print(f"  OK    cond objective forward/backward on CPU, loss {float(l):.3f}, LoRA scale {m['enc_m1'].classifier.scale}")
PY
echo
[ $FAIL = 0 ] && echo "PREFLIGHT PASSED -- safe to submit" || echo "PREFLIGHT FAILED -- do not launch"
