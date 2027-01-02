"""python3 ../exp94_external_baselines/patch94.py train96.py --dataset vtf|vtp --config 54E|A1|P|SimCLR|shared|CoMM|FactorCL|GMC|CrossSelf|DeCUR|FOCALnoTemp|InfMasking --seed 42 [--released]
--released: the split by file of the released loaders (its test trajectories are in training). Weights: icml_outputs/exp96/[released/]exp58|exp53/runs/<dataset>/<config>_s<seed>"""
import os
import sys

import torch

import pipe96 as P

a = sys.argv; rel = "--released" in a; out = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(P.TR.D.ROOT, "icml_outputs"), "exp96", "released" if rel else ""); os.makedirs(out, exist_ok=True); P.install(out, rel)
if rel: a.remove("--released")      # noqa: E701
if "--epochs" in a: j = a.index("--epochs"); P.TR.D.EPOCHS = {k: int(a[j + 1]) for k in P.TR.D.EPOCHS}; del a[j:j + 2]      # noqa: E701,E702
i = a.index("--config"); c = a[i + 1]; ds = a[a.index("--dataset") + 1]
if c in ("54E", "A1", "P", "SimCLR", "shared"):
    a += ["--exp", "exp53" if c == "shared" else "exp58", "--sampling", "standard"]; P.TR.main()
else:
    B = P.baselines(ds); B.OUT = out; a[i] = "--method"; a += ["--sampling", "standard"]
    if c in ("CoMM", "InfMasking"): W = torch.optim.AdamW; torch.optim.AdamW = lambda p, lr, weight_decay: W(p, lr=1e-4, weight_decay=weight_decay)      # noqa: E701,E702      run_scripts: optim.lr=1e-4 on this dataset
    B.main()
