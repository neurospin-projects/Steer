"""Exp96, Table 2 on MOSI, UR-FUNNY, MUsTARD: frozen models of the CoMM pipeline (Exp64, Exp94; the pipeline of InfMasking) with the released linear probe. No training.
    python3 patch94.py affect96.py --dataset mosi|humor|sarcasm        -> icml_outputs/exp96/affect/<dataset>.npz: predictions on validation and test, every preference
Released probe (evaluation/linear_probe.py): features as they are, constant by balanced accuracy, two-stage sweep.
  validation  fit on training samples only (constant on a 20 % hold-out of them), as `val_linear_probing` of InfMasking: used to choose the preference and the representation
  test        constant chosen on validation, refit on training + validation, as released"""
import json, os, sys, time      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp64_matched_pipelines", "exp58_realdata_steer")]; import pipe64 as P      # noqa: E402,E702
ds = sys.argv[sys.argv.index("--dataset") + 1]; B = os.environ.get("STEER_V2_OUT") or os.path.join(P.D.ROOT, "icml_outputs"); out = os.path.join(B, "exp64", "C"); P.install("C", ds, out); sys.path.append(os.environ.get("COMM_CODE") or os.path.join(P.D.ROOT, "CoMM"))
import torch                                                         # noqa: E402
import eval58 as E8                                                  # noqa: E402
from evaluation.linear_probe import train_linear_probe               # noqa: E402
from sklearn.model_selection import StratifiedShuffleSplit           # noqa: E402

E8.OUT = out; dev = "cuda"; d = P.A.Official(ds, "C", dev); P.D.Real = lambda *a, **k: d; y = {s: torch.as_tensor(d.y[s][:, 0].astype(np.int64), device=dev) for s in P.D.SPLITS}; g = {s: np.array([v.strip("b'").rsplit("_", 1)[0] for v in d.group[s]]) if ds == "mosi" else d.group[s] for s in P.D.SPLITS}; O, t0 = {}, time.time()
ho = next(StratifiedShuffleSplit(train_size=.8, random_state=48).split(np.ones((len(y["train"]), 1)), y["train"].cpu().numpy())); kw = dict(max_iter=100, combine_trainval=True, use_sklearn=False, multilabel=False, fastsearch=False)


def probe(X):
    a, b = (torch.as_tensor(i, device=dev) for i in ho); c = train_linear_probe(X["train"][a], y["train"][a], X["train"][b], y["train"][b], True, False, **kw); v = c.predict(X["valid"]); c = train_linear_probe(X["train"], y["train"], X["valid"], y["valid"], True, False, **kw); return v.cpu().numpy(), c.predict(X["test"]).cpu().numpy()


def feats(m, s):
    if m in ("CoMM", "InfMasking", "InfMaskingBest"):
        f = os.path.join(B, "exp62", "runs", ds, f"{'comm' if m == 'CoMM' else 'infmasking'}_s{s}", "features_best.npz" if m[-4:] == "Best" else "features.npz"); q = np.load(f); return {"C": {k: {"cat": torch.as_tensor(q[f"{k}_cat"], device=dev)} for k in P.D.SPLITS}}
    if m == "FactorCL":      # released code and its own loading of the data; same rows, checked on the labels
        q = np.load(os.path.join(B, "exp62", "runs", ds, f"factorcl_ssl_s{s}", "features.npz")); assert all(((q[f"{k}_y_raw"].reshape(len(y[k]), -1)[:, 0] > 0) == (y[k].cpu().numpy() > 0)).all() for k in P.D.SPLITS); return {"C": {k: {"cat": torch.as_tensor(np.concatenate([q[f"{k}_z1"], q[f"{k}_z2"]], 1), device=dev), "h1": torch.as_tensor(q[f"{k}_h1"], device=dev), "h2": torch.as_tensor(q[f"{k}_h2"], device=dev)} for k in P.D.SPLITS}}
    with torch.no_grad(): return E8.representations({"raw": "raw", "untrained": "untrained"}.get(m, f"exp58/{m}@{s}"), d, dev)[0]      # noqa: E701


for m in ("54E", "A1", "P", "SimCLR", "shared", "CrossSelf", "GMC", "FactorCL", "DeCUR", "FOCALnoTemp", "CoMM", "InfMasking", "InfMaskingBest", "raw", "untrained"):
    for s in (42, 43, 44) if m not in ("raw", "untrained") else (0,):
        R = feats(m, s); pr = list(R)
        for rep, bl in dict(heads=("r1", "u1", "r2", "u2"), r=("r1", "r2"), u=("u1", "u2"), cat=("cat",), enc=("h1", "h2"), m2=("m2",)).items():
            if not set(bl) <= set(R["C"]["train"]) or (rep in ("heads", "r", "u") and m not in dict(heads=("54E", "A1", "P"), r=("shared",), u=("SimCLR",))[rep]) or (rep == "enc" and m in ("CoMM", "InfMasking", "InfMaskingBest")): continue      # noqa: E701
            q = [probe({k: torch.cat([R[p][k][b] for b in bl], 1).float() for k in P.D.SPLITS}) for p in pr]; O[f"{m}/{s}/{rep}/valid"], O[f"{m}/{s}/{rep}/test"] = (np.stack(v).astype(np.int8) for v in zip(*q)); O[f"{m}/{s}/prefs"] = np.array(pr)
    f = lambda p, t: 50 * (p[:, t == 1].mean(1) + 1 - p[:, t == 0].mean(1)); print(m, {k.split("/", 1)[1]: f(v, y["test"].cpu().numpy()).round(1).tolist()[:4] for k, v in O.items() if k.startswith(m + "/") and k.endswith("test")}, f"{time.time() - t0:.0f} s", flush=True)      # noqa: E731
o = os.path.join(B, "exp96", "affect"); os.makedirs(o, exist_ok=True); np.savez_compressed(os.path.join(o, ds + ".npz"), **O, **{f"y/{s}": y[s].cpu().numpy() for s in ("valid", "test")}, **{f"group/{s}": np.unique(g[s], return_inverse=True)[1] for s in ("valid", "test")}); print("saved", ds)
