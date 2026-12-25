"""Exp69: every dataset in one format. L(source, model, rep, budget, metric) -> selection and test landscapes (seeds, 16 preferences, tasks), averaged over the labelled subsets and the budgets of a group. One preference for models without steering.
sources: tri | mm | own:humor | own:mosei | C:… | F:…   with humor, mosei, mosi, sarcasm"""
import functools
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs"); sys.path[:0] = [os.path.join(H, "..", "exp67_mmimdb")]
from regional67 import consensus, regional                          # noqa: E402

S = (42, 43, 44); BUD = {"5 %": (.05,), "10 %": (.1,), "few": (.05, .1), "25 %": (.25,), "all": (1.,)}; PF = np.array([(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3]); PT = [tuple(p) for p in PF]; CEN, NP = 15, 16; DIST = .5 * np.abs(PF[:, None] - PF[None]).sum(-1)
ix = lambda p: int(np.abs(PF - np.array(p)).sum(1).argmin()); R, U1, U2 = ix((1, 0, 0)), ix((0, 1, 0)), ix((0, 0, 1)); NMP = {"C": (1 / 3,) * 3, "R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1)}; pref = lambda s: ix(NMP.get(s) or [float(v) for v in s[1:].split("_")])      # noqa: E731,E702
SRC = ["tri", "mm", "own:mosei", "F:mosei", "C:mosei", "own:sent", "F:sent", "C:sent", "own:humor", "F:humor", "C:humor", "F:mosi", "C:mosi", "F:sarcasm", "C:sarcasm"]; DS = dict(av="AV-MNIST", tri="TriFeature", mm="MM-IMDb", mosei="MOSEI multitask", sent="MOSEI sentiment", nn="MOSEI non-neutral sentiment", humor="UR-FUNNY", mosi="MOSI", sarcasm="MUsTARD"); PIPE = dict(own="own pipeline", F="FactorCL pipeline", C="CoMM pipeline")
title = lambda s: DS[s] if ":" not in s else f"{DS[s.split(':')[1]]}, {PIPE[s.split(':')[0]]}"      # noqa: E731
METRIC = lambda s: "accuracy" if s == "tri" else "AP" if s == "mm" else "balanced accuracy"      # noqa: E731
STEER = ("A1", "54E", "54B", "C1", "E70", "E71"); REPN = dict(heads="[r1, u1, r2, u2]", enc="[h1, h2]", shared="[r1, r2]", unique="[u1, u2]", r1="r1", r2="r2", u1="u1", u2="u2", h1="h1", h2="h2")
MM_EL = None


def nm(p):
    p = PF[p]; return "centroid" if abs(p - 1 / 3).max() < .02 else {(1, 0, 0): "R", (0, 1, 0): "U1", (0, 0, 1): "U2"}.get(tuple(np.round(p, 2))) or "/".join(f"{100 * v:.0f}" for v in p)


@functools.lru_cache(None)
def _tri(model, seed):
    """{(rep, pref index, fraction, subset, task): (selection, held-out, test200)}"""
    old = model in ("SimCLR", "CoMM", "FactorCL", "CLIP", "GMC"); tag = f"{model}_s{seed}" if old or seed != 42 else model; tag, root = (f"{model}_s{seed}", os.path.join(X, "exp7071", "tri", f"{model}_s{seed}")) if model in ("E70", "E71") else (tag, os.path.join(X, "exp55_downstream")) if old or seed == 42 else (tag, os.path.join(X, "jeanzay", "exp56", tag)); f = lambda k: os.path.join(root, "cells", f"{k}_{tag}.npz"); best, seen = {}, set()      # noqa: E731
    A = {"r1r2": "shared", "u1u2": "unique"}
    if not os.path.exists(f("full")):
        return None
    for p, few in ((f("full"), 0), (f("cvlow"), 1), (f("cvrep"), 1), (f("cvrepmore"), 1), (os.path.join(X, "exp69", "tri", tag + ".npz"), 1), (os.path.join(X, "exp75", "tri", f"{model}_s{seed}_full.npz"), 0), (os.path.join(X, "exp75", "tri", f"{model}_s{seed}_low.npz"), 1)):      # exp75: encoders and heads joined
        if not os.path.exists(p):
            continue
        for i, r in enumerate(json.loads(str(np.load(p, allow_pickle=True)["rows"]))):
            if r.get("probe", "linear") != "linear" or r.get("norm", "unit") != "unit" or (r["frac"] < 1) != bool(few) or few and "cv" not in r:
                continue
            q = (A.get(r["rep"], r["rep"]), pref(r["pref"]), r["frac"], r["subset"] if few else 0, r["task"]); s = (r["cv"], -r["cv_loss"]) if few else (r["val"], -r["val_loss"])
            if q not in best or s > best[q][0]:
                best[q] = (s, 100 * r["heldout"], 100 * r["test"], (p, i))
    return {k: (100 * v[0][0], *v[1:]) for k, v in best.items()}, ["shape", "deformation", "texture"]


@functools.lru_cache(None)
def _real(src, model, seed):
    """{(rep, pref, fraction, subset, task): {metric: (selection, test)}}"""
    fam, ds = src.split(":"); ds = dict(mosei="mosei_multitask", sent="mosei_multitask").get(ds, ds); D = os.path.join(X, *(() if fam == "own" else ("exp64", fam)), "exp58", "cells", ds); c = [f"exp58__{model}@{seed}.npz", f"official__{model}@{seed}.npz"] + ([f"exp58__{model}.npz"] if seed == 42 else []) + [f"{model}.npz", f"exp53__{model}.npz"] * (seed == 42); f = next((os.path.join(D, q) for q in c if os.path.exists(os.path.join(D, q))), None)
    if ds == "nn":                                                   # second protocol: MOSEI without neutral samples (eval69nn.py)
        f = os.path.join(X, "exp69", "nn", fam, f"{model}@{seed}.npz"); f = f if os.path.exists(f) else None
    if f is None:
        return None
    o = {}
    for p in (f, os.path.join(X, "exp69", "real", f"{fam}_{ds}", f"{model}@{seed}.npz"), os.path.join(X, "exp75", "real", f"{fam}_{ds.replace('_multitask', '')}", f"{model}@{seed}.npz")):      # exp75: formats H, EH
        if not os.path.exists(p):
            continue
        q = np.load(p, allow_pickle=True); q = {k: q[k] for k in q.files if k != "bits"}; T = [str(t) for t in q["tasks"]]; r = json.loads(str(q["rows"])); V = np.array([z["frac"] == 1 for z in r]); M = {k: np.where(V[:, None, None], q[f"valid_{k}"], q[f"cv_{k}"]) for k in ("bal", "acc", "f1", "auc", "ce")}; ci = np.argmax(M["bal"].round(6) - 1e-6 * M["ce"], 2)
        for i, z in enumerate(r):
            for t, n in enumerate(T):
                if z["rep"] != "check_heads": o[z["rep"], pref(z["pref"]), z["frac"], z["subset"], n] = {k: (100 * float(M[k][i, t, ci[i, t]]), 100 * float(q[f"test_{k}"][i, t, ci[i, t]])) for k in ("bal", "acc", "f1", "auc")} | dict(at=(p, i, t, int(ci[i, t])))      # noqa: E701
    return o, T


@functools.lru_cache(None)
def _mm(model, seed):
    A = dict(m1="r1u1", m2="r2u2"); f = [os.path.join(X, q) for q in ([f"exp67/eval/B/{model}@{seed}.npz"] + ([f"exp67/eval/B/{model}.npz"] if seed == 42 else []) + [f"exp68b/eval/{model}@{seed}.{i}of{n}.npz" for n in (1, 2, 3) for i in range(n)])]; f = [p for p in f if os.path.exists(p)]
    if not f:
        return None
    o = {}
    for p in f:
        q = np.load(p, allow_pickle=True); q = {k: q[k] for k in q.files if k[:5] in ("prefs", "row_p", "row_r", "row_f", "row_s", "sel_a", "sel_f", "test_") and k != "test_pred"}; off = len(q["prefs"]) == 1 if "prefs" in q else model in ("P", "SimCLR")
        for i, (a, r, b, k) in enumerate(zip(q["row_pref"], q["row_rep"], q["row_frac"], q["row_subset"])):
            o[A.get(str(r), str(r)), CEN if off else int(a), round(float(b), 3), int(k)] = {m: (q[f"sel_{m}"][i] if m != "auc" else None, q[f"test_{m}"][i]) for m in ("ap", "f1", "auc")}
    return o, [str(c) for c in np.load(f[0], allow_pickle=True)["classes"]]


def seeds(src, model): return [s for s in S if (_tri(model, s) if src == "tri" else _mm(model, s) if src == "mm" else _real(src, model, s)) is not None]


@functools.lru_cache(None)
def L(src, model, rep="heads", bud="few", metric=None, sub=None):
    """-> selection, test: (seeds, preferences, tasks); None if absent. sub: one labelled subset instead of their mean"""
    ss, o = seeds(src, model), []
    for s in ss:
        if src == "tri":
            d, T = _tri(model, s); T = list(T); g = lambda r, p, f, k, t: (d[r, p, f, k, t][0], d[r, p, f, k, t][2 if metric == "test200" else 1])      # noqa: E731
        elif src == "mm":
            d, T = _mm(model, s); m = metric or "ap"
        else:
            d, T = _real(src, model, s); m = metric or "bal"; g = lambda r, p, f, k, t: d[r, p, f, k, t][m]      # noqa: E731
        P = [p for p in range(NP) if any(k[0] == rep and k[1] == p for k in d)] if model not in STEER else list(range(NP)); z = []
        for f in BUD[bud]:
            K = sorted({k[3] for k in d if k[0] == rep and k[2] == f}); K = K if sub is None else [k for k in K if k == sub]
            if not K or not P or any((rep, p, f, K[0]) + (() if src == "mm" else (T[0],)) not in d for p in P):
                return None
            z.append(np.mean([[[np.stack([np.nan * d[rep, p, f, k][m][1] if d[rep, p, f, k][m][0] is None else d[rep, p, f, k][m][0], d[rep, p, f, k][m][1]]) for p in P] if src == "mm" else [np.array([g(rep, p, f, k, t) for t in T]).T for p in P] for k in K]][0], 0))
        o.append(np.mean(z, 0))
    if not o:
        return None
    o = np.array(o); return o[:, :, 0], o[:, :, 1]      # (seeds, prefs, 2, tasks)


@functools.lru_cache(None)
def tasks(src): return tuple(_tri("P", 42)[1] if src == "tri" else _mm("P", 42)[1] if src == "mm" else _real(src, "P", 42)[1])


@functools.lru_cache(None)
def keep(src, bud):
    """tasks scored: MM-IMDb genres with 20 labelled positives in every subset, as in Exp67"""
    if src != "mm":
        return [0] if src[-4:] == "sent" else list(range(len(tasks(src))))
    import lib67b as B; return list(B.EL[{"few": "5-10 %", "25 %": "10 %", "all": "100 %"}.get(bud, bud)])


_memo = {}


def memo(fn):
    def g(V):
        k = (fn.__name__, V.shape, V.tobytes())
        if k not in _memo:
            _memo[k] = fn(V)
        return _memo[k]
    return g


@memo
def v1(V):
    """V1 consensus of every column, original function.  V (seeds, preferences, tasks)"""
    j = range(len(V)); return np.array([ix(consensus({s: dict(zip(PT, V[s, :, t])) for s in j}, PT, list(j))[0]) for t in range(V.shape[2])])


@memo
def reg(V):
    j = range(len(V)); q = [regional({s: dict(zip(PT, V[s, :, t])) for s in j}, PT, list(j)) for t in range(V.shape[2])]; return np.array([ix(p) for p, _ in q]), [i for _, i in q]


def common(V): return int(v1((V - V.mean(1, keepdims=True)).mean(2, keepdims=True))[0])      # one preference for all tasks: task means removed, then V1


def loso(V, T, how):
    """score on the left-out seed of the preference(s) chosen on the two others -> (seeds, tasks)"""
    o = []
    for j in range(len(V)):
        A = V[[k for k in range(len(V)) if k != j]]; n = V.shape[2]; t = np.arange(n)
        if how == "centroid": o.append(T[j, CEN])      # noqa: E701
        elif how == "v1": o.append(T[j, v1(A), t])      # noqa: E701
        elif how == "regional": o.append(T[j, reg(A)[0], t])      # noqa: E701
        elif how == "global": o.append(T[j, common(A)])      # noqa: E701
        elif how == "other": p = v1(A); o.append(np.array([T[j, np.delete(p, i), i].mean() for i in t]) if n > 1 else np.full(1, np.nan))      # noqa: E701,E702
        elif how == "random": o.append(T[j].mean(0))      # noqa: E701
        elif how == "vertices": W = [R, U1, U2]; q = [ix(consensus({s: {PT[p]: A[s, p, i] for p in W} for s in range(len(A))}, [PT[p] for p in W], list(range(len(A))))[0]) for i in t]; o.append(T[j, q, t])      # noqa: E701,E702
        elif how in ("hi", "lo"): m = A.mean(0); o.append(T[j, m.argmax(0) if how == "hi" else m.argmin(0), t])      # noqa: E701,E702
    return np.array(o)


def dc(V): Z = V - V.mean(1, keepdims=True); c = Z.mean(2, keepdims=True); return Z - c, c      # noqa: E702
def rk(V, ax=1): return np.argsort(np.argsort(V, ax), ax).astype(float)
def rho(V): r = rk(V); return np.array([np.mean([np.corrcoef(r[a, :, t], r[b, :, t])[0, 1] for a in range(len(V)) for b in range(a)]) for t in range(V.shape[2])])      # noqa: E702
def sg(v, d=1): return f"{np.nanmean(v):+.{d}f} (" + ", ".join(f"{x:+.{d}f}" for x in v) + ")"


def baselines(src): return {"tri": ("SimCLR", "CLIP", "CoMM", "FactorCL"), "mm": ("SimCLR", "comm", "factorcl")}.get(src) or (("SimCLR", "CoMM", "FactorCL") if src[:3] == "own" else ("SimCLR", "CoMM" if src[0] == "C" else "FactorCL"))


BREP = ("cat", "enc", "fused", "all", "unique", "heads")


def bestrep(src, model, bud):
    """joint representation of a baseline with the best mean selection score (never test)"""
    c = {r: L(src, model, r, bud) for r in BREP}; c = {r: q for r, q in c.items() if q is not None and q[0].shape[1] == 1}; k = keep(src, bud); return max(c, key=lambda r: c[r][0][..., k].mean()) if c else None


@functools.lru_cache(None)
def _arr(p, k): return np.load(p, allow_pickle=True)[k]


@functools.lru_cache(None)
def truth(src):
    """labels of the test units (tasks, n) and their resampling groups"""
    if src == "tri":
        q = np.load(os.path.join(X, "exp55_downstream", "labels.npz")); return np.array([q[f"{t}|heldout"] for t in tasks(src)]), np.arange(3000)
    p = next(iter(_real(src, "P", 42)[0].values()))["at"][0]; q = np.load(p, allow_pickle=True); n = int(q["n"]); y = np.unpackbits(q["y"], axis=-1)[keep(src, "all"), :n]; g = q["group"]; g = np.unique(g, return_inverse=True)[1] if len(g) == n and src.split(":")[1][:4] in ("mose", "mosi", "sent", "nn") else np.arange(n); return y, g


def correct(src, model, rep, bud, P):
    """mean correctness of every test unit, (tasks, n), over seeds, budgets and subsets. P (seeds, tasks): preference used"""
    y, _ = truth(src); o = np.zeros(y.shape); n = 0; T = tasks(src)
    for j, s in enumerate(seeds(src, model)):
        d = (_tri(model, s) if src == "tri" else _real(src, model, s))[0]
        for f in BUD[bud]:
            K_ = sorted({k[3] for k in d if k[0] == rep and k[2] == f})
            for k in K_:
                n += 1
                for t, w in enumerate(keep(src, bud)):
                    name = T[w]
                    v = d[rep, int(P[j][t]), f, k, name]; o[t] += (_arr(v[3][0], "pred")[v[3][1]][200:] == y[t]) if src == "tri" else np.unpackbits(_arr(v["at"][0], "bits")[v["at"][1], w, v["at"][3]])[:y.shape[1]] == y[t]
    return o / n


def boot(src, D, B=4000, seed=69):
    """95 % interval of a difference. MM-IMDb: D (tasks,) and genres are resampled; otherwise D (tasks, n) and test units (videos, clips, images) are, mean over tasks"""
    r = np.random.default_rng(seed)
    if src == "mm":
        m = D[r.integers(len(D), size=(B, len(D)))].mean(1)
    else:
        y, g = truth(src); G = g.max() + 1; W = r.multinomial(G, np.ones(G) / G, B).astype(float); m = 0
        for t in range(len(D)):
            a = lambda k: W @ np.bincount(g[k], D[t][k], G) / np.maximum(W @ np.bincount(g[k], minlength=G), 1)      # noqa: E731
            m = m + 100 * (a(y[t] >= 0) if src == "tri" else (a(y[t] == 1) + a(y[t] == 0)) / 2) / len(D)
    return tuple(float(v) for v in np.quantile(m, [.025, .975]))
