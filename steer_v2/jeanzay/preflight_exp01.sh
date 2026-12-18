#!/bin/bash
# STEER V2 exp01 -- READ-ONLY preflight on Jean-Zay. Writes nothing, launches nothing.
#   V2 code + ALL outputs : $SCRATCH/icml_v2/            (steer_v2/, icml_outputs/)
#   V1 code + data        : $SCRATCH/pareto_ssl_multibench (read only, never written)
# Run on a login node:  cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/preflight_exp01.sh
V2="$SCRATCH/icml_v2"
V1="$SCRATCH/pareto_ssl_multibench"
DATA="$V1/CoMM/data/tri15_corr00"
ENV="$SCRATCH/env_jeanzay"
export STEER_V1_ROOT="$V1" STEER_V2_OUT="$V2/icml_outputs"
FAIL=0
ok()  { echo "  OK    $*"; }
bad() { echo "  FAIL  $*"; FAIL=1; }

echo "== 1. layout"
[ -f "$V2/steer_v2/exp01_random_frozen/run.py" ] && ok "V2 code in $V2/steer_v2" || bad "steer_v2/ not synced into $V2"
[ -d "$V1/pareto_ssl" ] && ok "V1 code in $V1/pareto_ssl (read only)" || bad "missing $V1/pareto_ssl"
[ -f "$ENV/bin/activate" ] && ok "env $ENV" || bad "missing env $ENV"
[ -e "$V1/icml_outputs" ] && bad "$V1/icml_outputs exists -- V2 outputs must NOT be inside the ICLR tree" || ok "nothing V2 inside $V1"

echo "== 2. dataset (must equal local: metadata sha 6e01f8b07ad84dc6, 2800 + 2800 images)"
SHA=$(sha256sum "$DATA/metadata.json" 2>/dev/null | cut -c1-16)
[ "$SHA" = "6e01f8b07ad84dc6" ] && ok "metadata.json sha $SHA" || bad "metadata.json sha '$SHA'"
for d in M1_shape_R_U1 M2_texture_R_U2; do
  N=$(ls "$DATA/$d" 2>/dev/null | wc -l)
  [ "$N" = "2800" ] && ok "$d $N images" || bad "$d has $N images"
done

echo "== 3. V1 code used by exp01 (ast fingerprints vs local)"
source "$ENV/bin/activate"
cd "$V2"
python steer_v2/jeanzay/fingerprint.py --check steer_v2/jeanzay/fingerprint_local.json || FAIL=1

echo "== 4. imports + output guard (CPU, no file written)"
python - <<'PY' || FAIL=1
import os, sys
V1 = os.environ["STEER_V1_ROOT"]
sys.path.insert(0, os.path.join(V1, "pareto_ssl")); sys.path.insert(0, "steer_v2")
import torch, sklearn
from networks import AlexNetEncoder
from datasets import PairProbeDataset
from benchmark import _probe
from lib.paths import ICML, assert_writable
print(f"  OK    torch {torch.__version__}, sklearn {sklearn.__version__}")
print(f"  OK    outputs will go to {ICML}")
for p in (f"{V1}/pareto_ssl/results_corr_sweep/x", f"{V1}/Output/x", f"{V1}/icml_outputs/x"):
    try:
        assert_writable(p); print(f"  FAIL  guard allowed {p}"); sys.exit(1)
    except RuntimeError:
        print(f"  OK    guard blocks {p}")
os.chdir(V1)
ds = PairProbeDataset("CoMM/data/tri15_corr00", split="test", task="share")
x, y = ds[0]
print(f"  OK    probe dataset: {len(ds)} test pairs, image {tuple(x[0].shape)}")
PY

echo
[ $FAIL = 0 ] && echo "PREFLIGHT PASSED -- safe to sbatch" || echo "PREFLIGHT FAILED -- do not launch"
