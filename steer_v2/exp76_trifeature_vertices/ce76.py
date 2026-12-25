"""Exp76: shape is saturated in accuracy, so held-out cross-entropy and margins. Stored features, same probe as core55; ONE regularisation for the 16 preferences and all seeds (chosen on the mean validation cross-entropy), temperature fitted on validation.   python3 ce76.py      -> tables/ce76.npz"""
import os, sys, warnings      # noqa: E401

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp55_downstream"), os.path.join(H, "..", "exp69_unified_heads")]; import core55 as Q; import lib69 as K      # noqa: E402,E702
import json      # noqa: E402

TK = ("shape", "deformation", "texture"); FR = (.05, .1, .25, 1.); M = [("54E", 42), ("54E", 43), ("54E", 44), ("A1", 42), ("A1", 43), ("A1", 44)]


def root(m, s): t = m if s == 42 else f"{m}_s{s}"; return (os.path.join(K.X, "exp55_downstream") if s == 42 else os.path.join(K.X, "jeanzay", "exp56", t)), t      # noqa: E702


def one(m, s, name, rep):
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore"); rt, tg = root(m, s); F = os.path.join(rt, "features", tg); e = json.load(open(os.path.join(F, "audit.json")))["split_edges"]; Lb = np.load(os.path.join(rt, "labels.npz")); X = Q.features(F, name, rep, "unit"); S = [X[e[i]:e[i + 1]] for i in range(4)]; o = np.zeros((3, 4, 4, 2, 5))      # task, budget, C, (validation, held-out), (ce, ce with temperature, margin, 5 % quantile of margin, accuracy)
    with threadpool_limits(1):
        for a, t in enumerate(TK):
            y = [Lb[f"{t}|{k}"] for k in Q.SPLITS]
            for b, fr in enumerate(FR):
                for sub in (range(3) if fr < 1 else (0,)):
                    i = Q.subset(y[0], fr, sub, "multiclass"); sc = Q.StandardScaler().fit(S[0][i])
                    for c, cv in enumerate(Q.CS):
                        q = Q.fit("multiclass", cv, sc.transform(S[0][i]), y[0][i]); Z = [q.decision_function(sc.transform(S[k])) for k in (1, 3)]; ce = lambda z, u, h=0.: -log_softmax(z * np.exp(h), 1)[np.arange(len(u)), u].mean(); h = minimize_scalar(lambda h: ce(Z[0], y[1], h), bounds=(-4, 4), method="bounded").x      # noqa: E731
                        for k, z in enumerate(Z):
                            u = y[1 + 2 * k]; g = np.sort(np.where(np.eye(z.shape[1], dtype=bool)[u], -np.inf, z), 1)[:, -1]; d = (z[np.arange(len(u)), u] - g) / z.std(); o[a, b, c, k] += np.array([ce(z, u), ce(z, u, h), d.mean(), np.quantile(d, .05), 100 * (z.argmax(1) == u).mean()]) / (3 if fr < 1 else 1)
    return o


if __name__ == "__main__":
    PN = list(json.load(open(os.path.join(root("54E", 42)[0], "features", "54E", "audit.json")))["preferences"]); ix = [K.pref(p) for p in PN]; J = [(m, s, p, r) for m, s in M for r in ("heads", "enc") for p in PN]; R = Parallel(18)(delayed(one)(*j) for j in J); O = np.zeros((2, 3, 2, 16) + R[0].shape)
    for (m, s, p, r), v in zip(J, R): O[("54E", "A1").index(m), s - 42, ("heads", "enc").index(r), K.pref(p)] = v      # noqa: E701
    np.savez_compressed(os.path.join(H, "tables", "ce76.npz"), O=O); print("DONE", O.shape)
