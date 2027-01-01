"""Exp89 (protocol 89.3): margin of the frozen linear probe, 100 % of the labels, C chosen on validation.   python3 margin89.py --jobs 20  -> icml_outputs/exp89/margin.json
margin of an image = distance to the closest wrong boundary, min_k (f_y - f_k) / |w_y - w_k|, in the standardised space of the probe, divided by the r.m.s. distance of the images to their mean; negative = misclassified"""
import argparse
import json
import os
import warnings

[os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import numpy as np                                                  # noqa: E402
from joblib import Parallel, delayed                                # noqa: E402
from sklearn.linear_model import LogisticRegression                 # noqa: E402
from sklearn.metrics import log_loss                                # noqa: E402
from sklearn.preprocessing import StandardScaler                    # noqa: E402

import geom89 as G                                                  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=20); a = ap.parse_args()


def one(m, s, p, rep, j):
    warnings.filterwarnings("ignore"); b = (G.STEER if m in ("P", "A1", "54E") else G.OTHER)[rep]; Z = G.load(G.where(m, s), p, b); sc = StandardScaler().fit(Z[G.SP["train"]]); Z = sc.transform(Z); y = {q: G.Y[q][:, j] for q in G.SP}; best = None
    for c in (1e-2, .1, 1., 10.):      # grid and rule of core55: validation accuracy, then validation loss
        q = LogisticRegression(C=c, max_iter=1000, random_state=42).fit(Z[G.SP["train"]], y["train"]); v = Z[G.SP["val"]]; k = ((q.predict(v) == y["val"]).mean(), -log_loss(y["val"], q.predict_proba(v), labels=q.classes_))
        if best is None or k > best[0]: best = (k, q, c)      # noqa: E701
    q, o = best[1], {"C": best[2]}
    for t in ("test", "heldout"):
        X = Z[G.SP[t]]; f = X @ q.coef_.T + q.intercept_; w = np.sqrt(((q.coef_[:, None] - q.coef_[None]) ** 2).sum(-1)); i = np.arange(len(X)); d = (f[i, y[t]][:, None] - f) / np.maximum(w[y[t]], 1e-12); d[i, y[t]] = np.inf; d = d.min(1) / np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()); o[t] = dict(mean=float(d.mean()), median=float(np.median(d)), accuracy=float((d > 0).mean()))
    return o


J = [(m, s, p, rep, j) for m in ("P", "A1", "54E", "FactorCL", "CoMM", "GMC", "CLIP", "SimCLR") for s in (42, 43, 44) for p in (("C", "R", "U1", "U2") if m in ("A1", "54E") else ("C",)) for rep in (("four heads", "h1h2") if m in ("P", "A1", "54E") else ("cat",)) for j in range(3)]
Q = Parallel(a.jobs)(delayed(one)(*j) for j in J); json.dump({"|".join((m, str(s), rep, p, G.FAC[j])): q for (m, s, p, rep, j), q in zip(J, Q)}, open(os.path.join(G.IO, "exp89", "margin.json"), "w"), indent=1); print("DONE", len(J))
