"""Exp64, track 2 for the official models: the frozen features of Exp62 (FactorCL-SSL, CoMM) with the probes and label budgets of eval64.py, so that the baselines get the same selection. Files go next to those of the matched models: exp64/F|C/exp58/cells/<dataset>/official__FactorCL|CoMM@<seed>.npz
    python3 official_cells.py --family F --dataset mosi"""
import argparse
import json
import os
import time

import numpy as np
import torch

import pipe64 as P

ap = argparse.ArgumentParser(); ap.add_argument("--family", required=True); ap.add_argument("--dataset", required=True); a = ap.parse_args(); B = os.environ.get("STEER_V2_OUT") or os.path.join(P.D.ROOT, "icml_outputs"); ds = a.dataset; dev = "cuda"
import probe53 as PR                                                # noqa: E402
d = P.A.Official(ds, a.family, dev); g = d.group; Y = {s: torch.as_tensor(d.y[s].T, device=dev) for s in P.D.SPLITS}; name = "FactorCL" if a.family == "F" else "CoMM"; o = os.path.join(B, "exp64", a.family, "exp58", "cells", ds); os.makedirs(o, exist_ok=True)
if ds == "mosi":
    g = {s: np.array([v.strip("b'").rsplit("_", 1)[0] for v in x]) for s, x in g.items()}
for seed in (42, 43, 44):
    f = os.path.join(B, "exp62", "runs", ds.replace("_multitask", ""), f"{'factorcl_ssl' if a.family == 'F' else 'comm'}_s{seed}", "features.npz"); fp = os.path.join(o, f"official__{name}@{seed}.npz"); t0 = time.time()
    if os.path.exists(fp) or not os.path.exists(f):
        continue
    q = np.load(f); T = lambda s, k: torch.as_tensor(q[f"{s}_{k}"], device=dev)      # noqa: E731
    if a.family == "F":
        assert all(((q[f"{s}_y_raw"].reshape(len(d.len[s]), -1)[:, 0] > 0) == d.y[s][:, 0]).all() for s in P.D.SPLITS)      # same rows, same order
        Z = {s: dict(cat=torch.cat([T(s, "z1"), T(s, "z2")], 1), h1=T(s, "h1"), h2=T(s, "h2")) for s in P.D.SPLITS}; R = {"cat": ("cat",), "h1": ("h1",), "h2": ("h2",), "enc": ("h1", "h2")}
    else:
        Z = {s: dict(cat=T(s, "cat")) for s in P.D.SPLITS}; R = {"cat": ("cat",)}
    rows, M, bits = [], {}, []
    for rep, bl in R.items():
        X = {s: PR.join([Z[s][b] for b in bl]) for s in Z}
        for fr in (.05, .1, .25, 1.):
            for sub in range(5 if fr < 1 else 1):
                i = PR.subset(g["train"], fr, sub); m, s = PR.fit_eval(X["train"][i], Y["train"][:, i], {k: (X[k], Y[k]) for k in ("valid", "test")}, group=g["train"][i], cv_seed=sub); rows.append(dict(pref="C", rep=rep, frac=fr, subset=sub, n=len(i), dim=X["train"].shape[1])); bits.append(np.packbits((s["test"] > 0).cpu().numpy(), axis=-1)); [M.setdefault(f"{k}_{n}", []).append(v.cpu().numpy().astype(np.float32)) for k in m for n, v in m[k].items()]
    np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), tasks=np.array(d.tasks), bits=np.stack(bits), y=np.packbits(d.y["test"].T.astype(bool), axis=-1), n=len(d.y["test"]), group=g["test"], length=d.len["test"], **{k: np.stack(v) for k, v in M.items()}); os.replace(fp + ".tmp.npz", fp); print(ds, name, seed, len(rows), f"cells {time.time() - t0:.0f} s", flush=True)
