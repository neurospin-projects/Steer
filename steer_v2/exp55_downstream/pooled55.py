"""Exp55-ext section 2: one classifier for all preferences, or one per preference?  Linear probes on the two encoders (enc) and on the four heads (heads); Exp55 preprocessing.
A refit      trained and used at the same preference
B centroid   trained at the centroid, used at every preference
C pooled     trained on every labelled image at all 16 preferences; each copy has weight 1/16, so an image counts as much as in A and C means the same. No preference input
D sampled    trained on every labelled image at ONE random preference: the same number of rows as A
Logistic regression is solved to its optimum: the number of optimiser steps plays no role. C is chosen by 5-fold cross-validation inside the labelled images; all copies of an image are in the same fold. Below 100 % no validation label is used; at 100 % the 200 validation images choose C.
    python3 pooled55.py --root <out> --models A1 C1 54E 54B"""
import argparse
import json
import os
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import core55 as K

PROT = ("A", "B", "C", "D")


def job(root, model, rep, task, frac, sub):
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        fo = os.path.join(root, "features", model); L = np.load(os.path.join(root, "labels.npz")); P = list(json.load(open(os.path.join(fo, "audit.json")))["preferences"]); X = np.stack([K.features(fo, p, rep, "unit") for p in P]).astype(np.float32); y = L[f"{task}|train"]; ye = np.concatenate([L[f"{task}|test"], L[f"{task}|heldout"]]); ix = K.subset(y, frac, sub, "multiclass"); n = len(ix)
        rnd = np.random.default_rng([55, sub]).integers(len(P), size=n); f = np.random.default_rng(1000 + sub).permutation(n) % 5; Y = y[ix]; c0 = P.index("C"); out = {}

        def fit(prot, j, rows, c):
            if prot == "C":
                A, t, w = X[:, ix[rows]].reshape(-1, X.shape[2]), np.tile(Y[rows], len(P)), 1 / len(P)
            else:
                A, t, w = X[c0 if prot == "B" else j, ix[rows]] if prot != "D" else X[rnd[rows], ix[rows]], Y[rows], 1.0
            s = StandardScaler().fit(A); q = LogisticRegression(C=c * w, max_iter=400, tol=1e-4).fit(s.transform(A), t); return lambda Z: q.classes_[q.decision_function(s.transform(Z.reshape(-1, Z.shape[-1]))).argmax(1)].reshape(Z.shape[:-1])
        for prot in PROT:
            pred, acc, ch = np.zeros((len(P), len(ye)), np.uint8), np.zeros(len(P)), []
            for j in range(len(P)) if prot == "A" else (None,):
                js = [j] if prot == "A" else list(range(len(P))); cv = []
                for c in K.CS:
                    if frac < 1:
                        ok = np.zeros((len(js), n))
                        for k in range(5):
                            tr, va = np.flatnonzero(f != k), np.flatnonzero(f == k); ok[:, va] = fit(prot, j, tr, c)(X[js][:, ix[va]]) == Y[va]
                        cv.append(ok.mean(1))
                    else:
                        g = fit(prot, j, np.arange(n), c); cv.append((g(X[js][:, 2400:2600]) == L[f"{task}|val"]).mean(1))
                b = int(np.argmax([v.mean() for v in cv])); g = fit(prot, j, np.arange(n), K.CS[b]); pred[js] = g(X[js][:, 2600:]); acc[js] = cv[b]; ch.append(K.CS[b])
            out[prot] = (pred == ye, acc, ch)
        return dict(model=model, rep=rep, task=task, frac=frac, subset=sub), {k: np.packbits(v[0], axis=1) for k, v in out.items()}, {k: v[1] for k, v in out.items()}, {k: v[2] for k, v in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--fracs", nargs="+", type=float, default=[.05, .1]); ap.add_argument("--n-jobs", type=int, default=50); a = ap.parse_args()
    for m in a.models:
        for fr in a.fracs:
            fp = os.path.join(a.root, "cells", f"pooled{round(100 * fr)}_{m}.npz"); t0 = time.time()
            if os.path.exists(fp):
                continue
            J = [(r, t, s) for r in ("enc", "heads") for t in ("shape", "deformation", "texture") for s in range(5 if fr < 1 else 1)]; R = Parallel(n_jobs=min(a.n_jobs, len(J)))(delayed(job)(a.root, m, r, t, fr, s) for r, t, s in J)
            np.savez_compressed(fp + ".tmp.npz", rows=json.dumps([r[0] | dict(choice=r[3]) for r in R]), n=3200, **{f"ok_{p}": np.stack([r[1][p] for r in R]) for p in PROT}, **{f"cv_{p}": np.stack([r[2][p] for r in R]) for p in PROT}); os.replace(fp + ".tmp.npz", fp); print(f"pooled {m} {fr}: {time.time() - t0:.0f} s", flush=True)
