"""python3 train72.py --config P|A1|54E|SimCLR|shared --seed 42        STEER trainer (shared = L_R only, the CLIP-style baseline)
python3 train72.py --config CoMM|FactorCL --seed 42               baselines, base58.py
Weights: icml_outputs/exp72/exp58|exp53/runs/avmnist/<config>_s<seed>"""
import os
import sys

import pipe72 as P

out = os.environ.get("SMOKE_OUT") or P.M.BASE; os.makedirs(out, exist_ok=True); P.install(out); a = sys.argv; i = a.index("--config"); c = a[i + 1]
if c in ("CoMM", "FactorCL"):
    sys.path.append(os.environ.get("COMM_CODE") or os.path.join(P.TR.D.ROOT, "CoMM")); import base58 as B; B.OUT = out; a[i] = "--method"; a += ["--dataset", "avmnist", "--sampling", "standard"]; B.main()
else:
    a += ["--exp", "exp53" if c == "shared" else "exp58", "--dataset", "avmnist", "--sampling", "standard"]; P.TR.main()
