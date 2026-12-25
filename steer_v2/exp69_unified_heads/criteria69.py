"""Exp69, second protocol: the three criteria, per task.   python3 criteria69.py [source ...]      -> tables/json/criteria/<source>.json; tables: criteria_tables69.py
Clarification of the protocol: P and SimCLR, like every other baseline, are taken on their own best representation (four heads or encoders) by the selection score; P on the four heads is shown beside it."""
import functools
import json
import os
import sys

import numpy as np
import torch

import lib69 as K

B, GPU = 1000, "cuda"; OD = os.path.join(K.H, "tables", "json", "criteria"); os.makedirs(OD, exist_ok=True); M = np.mean; NAME = dict(comm="CoMM", factorcl="FactorCL", shared="CLIP-style", CLIP="CLIP-style", raw="input features"); RAWR = ("cat", "both", "both_clip"); BR = ("cat", "enc", "fused", "all", "unique", "heads") + RAWR
SOURCES = ["tri", "mm", "own:nn", "F:nn", "C:nn", "own:mosei", "F:mosei", "C:mosei", "own:sent", "F:sent", "C:sent", "own:humor", "F:humor", "C:humor", "F:mosi", "C:mosi", "F:sarcasm", "C:sarcasm"]


class Real:
    """accuracy or balanced accuracy: bootstrap over test units"""
    def __init__(s, src):
        s.src, s.bud, s.unit = src, ("few", "all"), {"tri": "images"}.get(src, "videos" if src.split(":")[-1][:4] in ("mose", "mosi", "sent", "nn") else "clips"); s.tasks = [K.tasks(src)[i] for i in K.keep(src, "all")]; y, g = K.truth(src); G = g.max() + 1; s.y, s.g, s.G = y, g, G; s.W = np.random.default_rng(69).multinomial(G, np.ones(G) / G, B).astype(float); s.models = ("P", "SimCLR", "CoMM", "FactorCL", "CLIP", "raw")

    def L(s, m, r, b):
        q = K.L(s.src, m, r, b); k = K.keep(s.src, b)
        if q is not None and s.src != "tri" and r == "unique":       # its predictions were not stored: no interval possible. The loss is printed
            e = [K.L(s.src, m, x, b) for x in BR if x != "unique"]; e = max(np.nanmean(v[0]) for v in e if v is not None and v[0].shape[1] == 1) if q[0].shape[1] == 1 else np.inf; np.nanmean(q[0]) > e and print(f"   {s.src} {b} {m}: [u1, u2] has a higher selection score by {np.nanmean(q[0]) - e:.2f}, test {np.nanmean(q[1]):.1f}"); return None
        return None if q is None else (q[0][..., k], q[1][..., k])

    def boot(s, m, r, b, P):
        D = K.correct(s.src, m, r, b, P); o = []
        for t in range(len(D)):
            a = lambda k: s.W @ np.bincount(s.g[k], D[t][k], s.G) / np.maximum(s.W @ np.bincount(s.g[k], minlength=s.G), 1); o.append(100 * (a(s.y[t] >= 0) if s.src == "tri" else (a(s.y[t] == 1) + a(s.y[t] == 0)) / 2))      # noqa: E731
        return np.array(o).T


class MM:
    """average precision per genre, last column = mean over the genres scored at that budget; bootstrap over films for a genre, over genres for the mean"""
    def __init__(s, src):
        s.src, s.bud, s.unit, s.models, s.q = src, ("few", "all"), "films", ("P", "SimCLR", "comm", "factorcl", "shared", "raw"), {}
        for m in ("54E", "A1") + s.models:
            for d in K.S:
                f = os.path.join(K.X, "exp69", "mmscores", f"{m}@{d}.npz")
                if os.path.exists(f): z = np.load(f); s.q[m, d] = {k: z[k] for k in z.files}      # noqa: E701,E702
        z = s.q["P", 42]; s.n = int(z["n"]); s.Y = torch.as_tensor(np.unpackbits(z["y"], axis=1)[:, :s.n], device=GPU, dtype=torch.float32); s.C = [str(c) for c in z["classes"]]; s.tasks = s.C + ["mean over genres"]; s.W = torch.as_tensor(np.random.default_rng(69).multinomial(s.n, np.ones(s.n) / s.n, B).astype(np.float32), device=GPU); s.rows = functools.lru_cache(None)(s._rows); s.one = functools.lru_cache(None)(s._one)

    def _rows(s, m, d, r, p, b):
        z = s.q[m, d]; p = p if len(set(z["row_pref"])) > 1 else z["row_pref"][0]; return tuple(np.flatnonzero((z["row_rep"] == r) & (z["row_pref"] == p) & np.isin(np.round(z["row_frac"], 3), K.BUD[b])))

    def L(s, m, r, b):
        S = [d for d in K.S if (m, d) in s.q]; NPr = range(K.NP) if m in K.STEER else (K.CEN,)
        if not S or not s.rows(m, S[0], r, K.CEN, b): return None      # noqa: E701
        k = K.keep("mm", b); o = [np.array([[s.q[m, d][x][list(s.rows(m, d, r, p, b))].mean(0) for p in NPr] for d in S]) for x in ("sel_ap", "test_ap")]; return tuple(np.concatenate([v, v[..., k].mean(-1, keepdims=True)], -1) for v in o)

    def _one(s, m, d, r, p, b):
        """(B, genres), mean over the labelled subsets"""
        o = 0; R = s.rows(m, d, r, p, b)
        for i in R:
            a = torch.as_tensor(s.q[m, d]["rank"][i].astype(np.int64), device=GPU).argsort(1, descending=True); w = s.W[:, a]; y = torch.gather(s.Y, 1, a)[None]; tp = (w * y).cumsum(-1); o = o + 100 * ((tp / w.cumsum(-1).clamp(min=1)) * w * y).sum(-1) / tp[..., -1].clamp(min=1)
        return (o / len(R)).cpu().numpy()

    def gw(s, b):
        """means over genres: resampling of the genres (protocol), same draws for every model"""
        n = len(K.keep("mm", b)); return np.random.default_rng(69).multinomial(n, np.ones(n) / n, B) / n

    def boot(s, m, r, b, P):
        S = [d for d in K.S if (m, d) in s.q]; o = 0; k = K.keep("mm", b)
        for j, d in enumerate(S):
            u = np.zeros((B, len(s.C))); pm = np.asarray(P[j])[:-1]; q = s.gw(b) @ s.q[m, d]["test_ap"][list(s.rows(m, d, r, int(P[j][-1]), b))].mean(0)[k]
            for p in set(pm.tolist()): u[:, pm == p] = s.one(m, d, r, int(p), b)[:, pm == p]      # noqa: E701
            o = o + np.concatenate([u, q[:, None]], 1)
        return o / len(S)


class Released(MM):
    """CoMM's released multilabel probe, all labels: weighted F1 and macro F1, one preference for all genres"""
    def __init__(s, src):
        super().__init__("mm"); s.src, s.bud, s.tasks = src, ("all",), ["weighted F1, 23 genres", "macro F1, 23 genres"]; s.models = ("P", "SimCLR", "comm", "factorcl", "shared", "raw"); s.V = {}; sv = s.q["P", 42]["support_valid"]; st = s.Y.sum(1).cpu().numpy(); s.get = functools.lru_cache(None)(s._get); s.sv, s.st = sv, st

    def _get(s, m, d, r):
        """validation F1, test F1 (preferences, genres), predictions (preferences, genres, bytes)"""
        if (m, d) in s.q and r == "heads" and "released_pred" in s.q[m, d] and len(s.q[m, d]["released_pred"]):
            z = s.q[m, d]; o = np.argsort(z["released_pref"]); return z["released_valid"][o], z["released_test"][o], z["released_pred"][o]
        f = os.path.join(K.X, "exp67", "eval", "A", f"{m}@{d}.npz"); f = f if os.path.exists(f) else os.path.join(K.X, "exp67", "eval", "A", f"{m}.npz") if d == 42 else f
        if not os.path.exists(f): return None      # noqa: E701
        z = np.load(f); k = [q for q in z.files if q.split("|")[0] == r and q.endswith("|valid")]; k = sorted(k, key=lambda q: int(q.split("|")[1])); k = k[-1:] if m == "comm" else k; return None if not k else tuple(np.stack([z[q[:-5] + x] for q in k]) for x in ("valid", "test", "pred"))

    def L(s, m, r, b):
        q = [s.get(m, d, r) for d in K.S]; q = [v for v in q if v is not None]
        if not q or b != "all": return None      # noqa: E701
        f = lambda F, w: np.stack([(F * w).sum(-1) / w.sum(), F.mean(-1)], -1); return np.array([f(v[0], s.sv) for v in q]), np.array([f(v[1], s.st) for v in q])      # noqa: E731

    def boot(s, m, r, b, P):
        o, n = 0, 0
        for d, pr in zip([d for d in K.S if s.get(m, d, r) is not None], P):
            z = s.get(m, d, r)[2]; c = []
            for i in range(2):
                p = torch.as_tensor(np.unpackbits(z[int(pr[i]) if len(z) > 1 else 0], axis=1)[:, :s.n], device=GPU, dtype=torch.float32); tp, sp, sy = s.W @ (p * s.Y).T, s.W @ p.T, s.W @ s.Y.T; F = 200 * tp / (sp + sy).clamp(min=1); c.append((((F * sy).sum(1) / sy.sum(1)) if i == 0 else F.mean(1)).cpu().numpy())
            o, n = o + np.stack(c, 1), n + 1
        return o / n


class AV:
    """Exp72, AV-MNIST: top-1 accuracy, 10 classes; bootstrap over the recordings of the test set. Only seeds whose cell file exists"""
    F = dict(CLIP="shared")

    def __init__(s, src):
        s.src, s.bud, s.unit, s.tasks, s.models, s.q = src, ("few", "all"), "recordings", ["digit"], ("P", "SimCLR", "CoMM", "FactorCL", "CLIP", "raw"), {}
        for m in ("54E", "A1") + s.models:
            for d in K.S:
                f = os.path.join(K.X, "exp72", "cells", f"{s.F.get(m, m)}@{d}.npz")
                if os.path.exists(f): z = np.load(f); s.q[m, d] = dict(rows=json.loads(str(z["rows"])), pred=z["pred"], y=z["y"], g=np.unique(z["group"], return_inverse=True)[1])      # noqa: E701,E702
        z = s.q["raw", 42]; s.g, G = z["g"], z["g"].max() + 1; s.W = np.random.default_rng(69).multinomial(G, np.ones(G) / G, B).astype(float); s.den = s.W @ np.bincount(s.g, minlength=G)

    def seeds(s, m): return [d for d in K.S if (m, d) in s.q]

    def ix(s, m, d, r, p, b):
        R = s.q[m, d]["rows"]; one = len({x["pref"] for x in R if x["rep"] == r}) == 1; return [i for i, x in enumerate(R) if x["rep"] == r and (one or K.pref(x["pref"]) == p) and round(x["frac"], 3) in K.BUD[b]]

    def L(s, m, r, b):
        S = s.seeds(m)
        if not S or not s.ix(m, S[0], r, K.CEN, b): return None      # noqa: E701
        NPr = range(K.NP) if m in K.STEER else (K.CEN,); return tuple(np.array([[[np.mean([s.q[m, d]["rows"][i][x] for i in s.ix(m, d, r, p, b)])] for p in NPr] for d in S]) for x in ("selection", "test"))

    def boot(s, m, r, b, P):
        o = []
        for j, d in enumerate(s.seeds(m)):
            z = s.q[m, d]; i = s.ix(m, d, r, int(np.ravel(P[j])[0]), b); o.append(100 * (s.W @ np.bincount(s.g, (z["pred"][i] == z["y"]).mean(0))) / s.den)
        return np.mean(o, 0)[:, None]


class MF1:
    """MM-IMDb with few labels: macro F1 of our probe (threshold set inside the labelled subset), one preference for all genres; resampling of the genres"""
    def __init__(s, src): s.src, s.bud, s.unit, s.tasks, s.models = src, ("few",), "genres", ["macro F1, mean of genres"], ("P", "SimCLR", "comm", "factorcl", "shared", "raw")

    def g(s, m, r, b):
        try: q = K.L("mm", m, r, b, "f1")      # noqa: E701
        except (KeyError, FileNotFoundError): return None      # noqa: E701
        return None if q is None else tuple(v[..., K.keep("mm", b)] for v in q)

    def L(s, m, r, b): q = s.g(m, r, b); return None if q is None else tuple(v.mean(-1, keepdims=True) for v in q)      # noqa: E702

    def boot(s, m, r, b, P):
        T = s.g(m, r, b)[1]; n = T.shape[-1]; W = np.random.default_rng(69).multinomial(n, np.ones(n) / n, B) / n; return (W @ np.mean([T[j, int(np.ravel(P[j])[0]) if T.shape[1] > 1 else 0] for j in range(len(T))], 0))[:, None]


def picks(V, how):
    """preference of every left-out seed, chosen on the other seeds -> (seeds, tasks)"""
    o = []
    for j in range(len(V)):
        A = V[[k for k in range(len(V)) if k != j]]; m = A.mean(0); o.append(K.v1(A) if how == "v1" else m.argmax(0) if how == "hi" else m.argmin(0))
    return np.array(o)


def at(T, P): return np.array([T[j, P[j] if T.shape[1] > 1 else 0, np.arange(T.shape[2])] for j in range(len(T))])
def iv(a, b): return np.quantile(a - b, [.025, .975], axis=0).T.tolist()      # noqa: E302


def run(src):
    S = Released(src) if src == "mm:general" else MM(src) if src == "mm" else AV(src) if src == "av" else MF1(src) if src == "mm:f1" else Real(src); out = dict(source=src, title="MM-IMDb, released multilabel probe" if src == "mm:general" else "MM-IMDb, our probe" if src == "mm:f1" else K.title(src), unit=S.unit, tasks=S.tasks, budgets={})
    for b in S.bud:
        base = {}; nt = len(S.tasks)
        for m in S.models:
            c = {r: S.L(m, r, b) for r in BR}; c = {r: q for r, q in c.items() if q is not None and q[0].shape[1] == 1}
            if m == "P" and "heads" in c: base["P, four heads"] = ("P", "heads", c["heads"])      # noqa: E701
            if c: r = max(c, key=lambda r: np.nanmean(c[r][0])); base[NAME.get(m, m)] = (m, r, c[r])      # noqa: E701,E702
        Q = {k: dict(rep=r, seeds=q[1][:, 0].tolist(), test=q[1][:, 0].mean(0).tolist()) for k, (m, r, q) in base.items()}; bt = {k: S.boot(m, r, b, np.full((len(q[1]), nt), K.CEN)) for k, (m, r, q) in base.items()}; names = [k for k in base if k != "P, four heads"]; res = {}
        for m in ("54E", "A1"):
            V, T = S.L(m, "heads", b); P = {h: picks(V, h) for h in ("v1", "hi", "lo")}; P["cen"] = np.full(P["v1"].shape, K.CEN); s = {h: at(T, p) for h, p in P.items()}; bs = {h: S.boot(m, "heads", b, p) for h, p in P.items()}; rg, inf = K.reg(V); d3 = {}
            for k in base:
                x = np.asarray(Q[k]["seeds"]); d = s["v1"] - (x if len(x) == 3 else x.mean(0)); d3[k] = dict(seeds=d.T.tolist(), mean=d.mean(0).tolist(), interval=iv(bs["v1"], bt[k]))
            res[m] = dict(sel=V.tolist(), test=T.tolist(), score={h: v.tolist() for h, v in s.items()}, span=dict(raw=(T.mean(0).max(0) - T.mean(0).min(0)).tolist(), seeds=(s["hi"] - s["lo"]).T.tolist(), interval=iv(bs["hi"], bs["lo"]), up=(s["hi"] - s["cen"]).T.tolist(), down=(s["cen"] - s["lo"]).T.tolist()), gain=dict(seeds=(s["v1"] - s["cen"]).T.tolist(), interval=iv(bs["v1"], bs["cen"])), against=d3, best=V.argmax(1).T.tolist(), v1=K.v1(V).tolist(), regional=rg.tolist(), state=[i["state"] for i in inf], near=[i["near_optimal"] for i in inf], rho=K.rho(V).tolist()); res[m]["_b"] = bs["v1"]; kq = list(range(nt)) if src != "mm" else [int(i) for i in K.keep("mm", b)]; mb = {k: np.nanmean(bt[k][:, kq], 1) if src != "mm" else S.gw(b) @ np.asarray(Q[k]["seeds"])[:, kq].mean(0) for k in base}; ob = bs["v1"][:, kq].mean(1) if src != "mm" else S.gw(b) @ s["v1"][:, kq].mean(0); me = {k: np.nanmean(np.asarray(Q[k]["seeds"])[:, kq], 1) for k in base}; own = s["v1"][:, kq].mean(1); res[m]["mean_own"] = dict(centroid=float(s["cen"][:, kq].mean()), selected=own.tolist(), base={k: float(me[k].mean()) for k in base}, against={k: dict(seeds=(own - (me[k] if len(me[k]) == 3 else me[k].mean())).tolist(), interval=np.quantile(ob - mb[k], [.025, .975]).tolist()) for k in base})
        d = np.array(res["54E"]["score"]["v1"]) - np.array(res["A1"]["score"]["v1"]); res["54E"]["against_A1"] = dict(seeds=d.T.tolist(), interval=iv(res["54E"].pop("_b"), res["A1"].pop("_b"))); st = [max(names, key=lambda k: Q[k]["test"][t]) for t in range(nt)]; kp = list(range(nt)) if src != "mm" else [int(i) for i in K.keep("mm", b)] + [nt - 1]
        for m in ("54E", "A1"):
            v = []
            for t in range(nt):
                q = res[m]; sp, si = np.array(q["span"]["seeds"][t]), q["span"]["interval"][t]; c1 = "yes" if sp.min() > 0 and si[0] > 0 else "no" if sp.mean() <= 0 else "inconclusive"; bp = q["best"][t]; near = all(K.DIST[a, e] <= .25 + 1e-9 for a in bp for e in bp); c2 = "yes" if q["rho"][t] >= .5 and q["state"][t] != "flat" else "no" if q["rho"][t] < .5 and not near else "inconclusive"
                z = q["against"][st[t]]; c3 = "outperforming" if z["interval"][t][0] > 0 and min(z["seeds"][t]) > 0 else "underperforming" if z["interval"][t][1] < 0 and max(z["seeds"][t]) < 0 else "inconclusive"; v.append([c1, c2, c3])
            res[m]["verdict"] = v
        out["budgets"][b] = dict(baselines=Q, strongest=st, models=res, kept=kp); print(src, b, [(S.tasks[t], *res["54E"]["verdict"][t]) for t in kp][-8:], flush=True)
    json.dump(out, open(os.path.join(OD, src.replace(":", "_") + ".json"), "w"))


if __name__ == "__main__":
    [run(s) for s in (sys.argv[1:] or SOURCES)]
