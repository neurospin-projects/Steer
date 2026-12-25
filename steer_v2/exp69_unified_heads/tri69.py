"""Exp69, TriFeature: the cells missing from Exp55/56, with core55.cell unchanged, on stored features.   python3 tri69.py --root <folder> --model <name>
  low    5, 10, 25 % (choice inside the labelled images): joined heads, joined encoders, [r1,r2], [u1,u2], [r1,u1], [r2,u2]; what already exists is read from the old files
  fixed  classifier fitted at the centroid, applied at the 16 preferences, heads and enc, 10 and 100 %        -> icml_outputs/exp69/tri/<model>.npz"""
import argparse, json, os, sys, time, warnings      # noqa: E401

import numpy as np
from joblib import Parallel, delayed

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp55_downstream")); import core55 as K      # noqa: E402,E702
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--model", required=True); ap.add_argument("--n-jobs", type=int, default=20); a = ap.parse_args(); t0 = time.time(); OD = os.path.join(H, "..", "..", "icml_outputs", "exp69", "tri"); os.makedirs(OD, exist_ok=True); fp = os.path.join(OD, a.model + ".npz")
if os.path.exists(fp):
    sys.exit(0)
T = json.load(open(os.path.join(a.root, "tasks.json"))); au = json.load(open(os.path.join(a.root, "features", a.model, "audit.json"))); PF = list(au["preferences"]); B = set(au["blocks"]); have = lambda f: os.path.exists(os.path.join(a.root, "cells", f"{f}_{a.model}.npz")); reps = [r for r in ("heads", "enc", "r1r2", "u1u2", "r1u1", "r2u2", "cat") if set(K.REPS[r]) <= B]      # noqa: E731
J = [dict(pref=p, rep=r, task=t, frac=f, sub=s, cv=True) for f in (.25, .1, .05) for r in reps if f == .25 or r not in ("heads", "enc", "cat") or not have("cvlow") for s in range(5) for p in PF for t in T]


def fixed(rep, task, frac, sub):
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        L = np.load(os.path.join(a.root, "labels.npz")); e = au["split_edges"]; F = os.path.join(a.root, "features", a.model); X = K.features(F, "C", rep, "unit"); y = {s: L[f"{task}|{s}"] for s in K.SPLITS}; ix = K.subset(y["train"], frac, sub, "multiclass"); A, ya = X[:e[1]][ix], y["train"][ix]; q = []
        for c in K.CS:
            sc = K.StandardScaler().fit(A); m = K.fit("multiclass", c, sc.transform(A), ya)
            if frac == 1:
                V = sc.transform(X[e[1]:e[2]]); q.append(((m.score(V, y["val"]), -K.loss("multiclass", y["val"], m, V)), sc, m))
            else:
                f = np.random.default_rng(1000 + sub).permutation(len(ix)) % 5; ok, ls = 0, []
                for k in range(5):
                    u, v = f != k, f == k; s2 = K.StandardScaler().fit(A[u]); m2 = K.fit("multiclass", c, s2.transform(A[u]), ya[u]); ok += (m2.predict(s2.transform(A[v])) == ya[v]).sum(); ls.append(K.loss("multiclass", ya[v], m2, s2.transform(A[v])))
                q.append(((ok / len(ix), -np.mean(ls)), sc, m))
        _, sc, m = max(q, key=lambda z: z[0]); o = []
        for p in PF:
            Z = sc.transform(K.features(F, p, rep, "unit")); o.append(dict(pref=p, rep=rep, task=task, frac=frac, subset=sub, valid=100 * m.score(Z[e[1]:e[2]], y["val"]), test=100 * m.score(Z[e[2]:e[3]], y["test"]), heldout=100 * m.score(Z[e[3]:e[4]], y["heldout"])))
        return o


with Parallel(a.n_jobs) as pool:
    Q = [r for q in pool(delayed(K.cell)(a.root, a.model, spec=T[j["task"]], **j) for j in J) for r in q]; print(a.model, len(J), "cells", f"{time.time() - t0:.0f} s", flush=True); FX = [r for q in pool(delayed(fixed)(r, t, f, s) for r in reps if r in ("heads", "enc") and len(PF) > 1 for t in T for f in (.1, 1.) for s in (range(5) if f < 1 else (0,))) for r in q]
np.savez_compressed(fp + ".tmp.npz", rows=json.dumps([r[0] for r in Q]), pred=np.stack([r[1] for r in Q]), fixed=json.dumps(FX)); os.replace(fp + ".tmp.npz", fp); print("DONE", a.model, f"{time.time() - t0:.0f} s", flush=True)
