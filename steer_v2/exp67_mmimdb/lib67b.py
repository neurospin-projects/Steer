"""Shared loading for EXP67B (stability67.py, taskdep67.py, fig67b.py)"""
import json
import os

import numpy as np

import probe67 as P

H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs"); S = (42, 43, 44); FR = {"5 %": (.05,), "10 %": (.10,), "5-10 %": (.05, .10), "100 %": (1.0,)}
SC = json.load(open(os.path.join(H, "tables", "screening.json"))); C = SC["classes"]; G = len(C); PF = np.array([tuple(p) for p in np.load(os.path.join(X, "exp67", "eval", "B", "54E@42.npz"))["prefs"]]); CEN = 15; NP = len(PF); PT = [tuple(p) for p in PF]
RAW = {k: np.array(SC[f"{k}|1.0"]) for k in ("poster", "plot", "both")}; ADV = RAW["poster"] - RAW["plot"]; IP, IT = RAW["both"] - RAW["plot"], RAW["both"] - RAW["poster"]; GROUP = np.where(ADV >= 5, 0, np.where(ADV <= -5, 2, 1)); GN = ("poster-dominant", "balanced", "plot-dominant"); COMB = np.minimum(IP, IT) >= 5
DIST = .5 * np.abs(PF[:, None] - PF[None]).sum(-1); ix = lambda p: int(np.abs(PF - np.array(p)).sum(1).argmin()); R, U1, U2 = ix((1, 0, 0)), ix((0, 1, 0)), ix((0, 0, 1))      # noqa: E731,E702
_Y = np.load(os.path.join(X, "exp67", "data", "clean_train_pooled.npz"))["y"]; EL = {k: np.flatnonzero(np.all([_Y[P.subset(len(_Y), f, s)].sum(0) >= P.MIN_POS for f in v for s in P.BUDGETS[f]], 0)) for k, v in FR.items()}; _c = {}


def nm(p):
    p = PF[p] if np.ndim(p) == 0 else np.array(p); return "centroid" if abs(p - 1 / 3).max() < .02 else {(1, 0, 0): "R", (0, 1, 0): "U1", (0, 0, 1): "U2"}.get(tuple(np.round(p, 2))) or "/".join(f"{100 * v:.0f}" for v in p)


def load(m, fr, key="sel_ap", rep="enc"):
    """(3 seeds, 16 preferences, 23 genres); one preference for models without steering"""
    k = (m, fr, key, rep)
    if k not in _c:
        root = "exp68" if "_m" in m else "exp67"; o = []
        for s in S:
            q = np.load(os.path.join(X, root, "eval", "B", f"{m}@{s}.npz")); v = q[key]; o.append(np.mean([[v[(q["row_rep"] == rep) & np.isclose(q["row_frac"], f) & (q["row_pref"] == p)].mean(0) for p in range(len(q["prefs"]))] for f in FR[fr]], 0))
        _c[k] = np.array(o)
    return _c[k]


def eps(V): return V.std(0).mean(0)                                  # V1 tolerance (population SD, as in consensus_pick.py), per genre      (seeds, preferences, …)


def v1(V):
    """index of the V1 consensus of every column; the original function"""
    from regional67 import consensus
    j = range(len(V)); return np.array([ix(consensus({s: dict(zip(PT, V[s, :, t])) for s in j}, PT, list(j))[0]) for t in range(V.shape[2])])


def dc(V):
    """double centering per seed: genre-by-preference interaction, common preference effect"""
    Z = V - V.mean(1, keepdims=True); c = Z.mean(2, keepdims=True); return Z - c, c


rk = lambda V, ax: np.argsort(np.argsort(V, ax), ax).astype(float)      # noqa: E731
sg = lambda v, d=2: f"{np.mean(v):+.{d}f} (" + ", ".join(f"{x:+.{d}f}" for x in v) + ")"      # noqa: E731


def groupick(V, members):
    """V1 consensus on the mean landscape of some genres, genre means removed. V (seeds, preferences, genres)"""
    return int(v1((V - V.mean(1, keepdims=True))[:, :, members].mean(2, keepdims=True))[0])
