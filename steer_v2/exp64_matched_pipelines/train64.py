"""python3 train64.py --family C --dataset humor --config 54E --seed 42        (P | A1 | 54E | SimCLR; other options are those of train53.py)
Weights: icml_outputs/exp64/<family>/exp58/runs/<dataset>/<config>_s<seed>  ("exp58" = the configuration family of the trainer)"""
import json
import os
import sys

import pipe64 as P

a = sys.argv; g = lambda k: a[a.index(k) + 1]; fam, ds = g("--family"), g("--dataset"); out = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(P.D.ROOT, "icml_outputs"), "exp64", fam); i = a.index("--family"); del a[i:i + 2]; os.makedirs(out, exist_ok=True)
P.install(fam, ds, out); P.official_optimisation(); a += ["--exp", "exp58", "--sampling", "standard"]; print("pipeline", json.dumps(dict(family=fam, batch=P.D.B, epochs=P.A.EPOCHS, optimiser="Adam 1e-4" if fam == "F" else "AdamW 1e-3, weight decay 1e-2", clipping=None)), flush=True); P.TR.main()
