"""Exp89: post-hoc removal of the shape directions at the centroid, then the frozen probe (core55.cell).   python3 remove89.py --jobs 20  -> icml_outputs/exp89/removal.json"""
import argparse
import json
import os
import shutil
import sys
import time

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import numpy as np                                                  # noqa: E402
from joblib import Parallel, delayed                                # noqa: E402

import geom89 as G                                                  # noqa: E402
import core55 as K                                                  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=20); a = ap.parse_args(); t0 = time.time(); R = os.path.join(G.IO, "exp89", "removal"); os.makedirs(R, exist_ok=True); [shutil.copy(os.path.join(G.E55, f), R) for f in ("labels.npz", "tasks.json")]; T = json.load(open(os.path.join(R, "tasks.json"))); N = []
for m in ("A1", "54E"):
    for s in (42, 43, 44):
        fd = G.where(m, s); g = np.random.default_rng([89, s])
        for kind in ("none", "shape", "random"):
            n = f"{m}_s{s}_{kind}"; q = os.path.join(R, "features", n); os.makedirs(q, exist_ok=True); shutil.copy(os.path.join(fd, "audit.json"), q); N.append(n)
            for b in ("h1", "h2", "r1", "r2", "u1", "u2"):
                z = np.load(os.path.join(fd, f"C__{b}.npy")).astype(np.float64); z = z / np.linalg.norm(z, axis=1, keepdims=True); y = G.Y["train"][:, 0]; y = g.permutation(y) if kind == "random" else y
                if kind != "none": M = G.means(z[:2400], y, 15); U = np.linalg.svd(M, full_matrices=False)[2][:14].T; mu = z[:2400].mean(0); z = z - (z - mu) @ U @ U.T; z = z / np.linalg.norm(z, axis=1, keepdims=True)      # noqa: E701,E702
                np.save(os.path.join(q, f"C__{b}.npy"), z.astype(np.float32))
J = [dict(model=n, pref="C", rep=r, task=t, **f) for n in N for r in ("heads", "enc") for t in T for f in [dict(frac=1.0)] + [dict(frac=.05, sub=s, cv=True) for s in range(5)]]; print(len(J), "cells", flush=True)
Q = Parallel(a.jobs)(delayed(K.cell)(R, j["model"], spec=T[j["task"]], **{k: v for k, v in j.items() if k != "model"}) for j in J); o = {}
for j, c in zip(J, Q):
    r = [q[0] for q in c]; w = max(r, key=(lambda q: (q["val"], -q["val_loss"])) if j["frac"] == 1 else (lambda q: (q["cv"], -q["cv_loss"]))); o.setdefault("|".join((j["model"], j["rep"], j["task"], str(j["frac"]))), []).append((w["test"], w["heldout"]))
json.dump({k: np.mean(v, 0).tolist() for k, v in o.items()}, open(os.path.join(G.IO, "exp89", "removal.json"), "w"), indent=1); shutil.rmtree(os.path.join(R, "features")); print("DONE", f"{time.time() - t0:.0f} s")
