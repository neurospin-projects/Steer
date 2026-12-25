"""Exp69, questions 1 to 6, one source.   python3 analyze69.py --source C:mosi    -> tables/json/<source>.json  (tables69.py writes the tables)"""
import argparse
import itertools
import json
import os

import numpy as np

import lib69 as K

ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); src = ap.parse_args().source; S = K.S; J = dict(source=src, tasks=list(K.tasks(src)), metric=K.METRIC(src)); f = lambda v: np.asarray(v, float).round(4).tolist(); CEN, NP = K.CEN, K.NP      # noqa: E731,E702
SYM = [np.array([K.ix(K.PF[p][list(q)]) for p in range(NP)]) for q in itertools.permutations(range(3))]


def picks(V, how):
    """(seeds, tasks) preference used on each left-out seed"""
    o = []
    for j in range(len(V)):
        A = V[[k for k in range(len(V)) if k != j]]; o.append(np.full(V.shape[2], CEN) if how == "centroid" else K.v1(A) if how == "v1" else K.reg(A)[0] if how == "regional" else np.full(V.shape[2], K.common(A)))
    return np.array(o)


def agreement(V):
    """per task and overall; V selection scores (3 seeds, 16, tasks)"""
    n = V.shape[2]; b = V.argmax(1); c = K.v1(V); g, info = K.reg(V); r = V.max(1, keepdims=True) - V; eps = V.std(0).mean(0); ok = r <= eps + 1e-9; pr = [(0, 1), (0, 2), (1, 2)]; d = np.array([[K.DIST[b[x, t], b[y, t]] for x, y in pr] for t in range(n)]); h = np.zeros(n)
    for j in range(3):
        h += ok[j, K.v1(V[[k for k in range(3) if k != j]]), np.arange(n)] / 3
    flat = (ok.mean(1) >= .75).sum(0) >= 2; q = dict(best=b.T.tolist(), v1=c.tolist(), regional=g.tolist(), state=[i["state"] for i in info], accept=[int(ok[:, c[t], t].sum()) for t in range(n)], accept_centroid=ok[:, CEN].sum(0).tolist(), eps=f(eps), exact=[len(set(b[:, t])) == 1 for t in range(n)], near=[bool((d[t] <= .25 + 1e-9).all()) for t in range(n)], distance=f(d.mean(1)), rho=f(K.rho(V)), regret=f(r[:, c, np.arange(n)].mean(0)), overlap=f([np.mean([(ok[x, :, t] & ok[y, :, t]).sum() / max(1, (ok[x, :, t] | ok[y, :, t]).sum()) for x, y in pr]) for t in range(n)]), acceptable=f(ok.mean(1).mean(0)), flat=flat.tolist(), heldout_accept=f(h), spread=f(np.ptp(V.mean(0), axis=0)))
    N = [[], [], []]
    for a in SYM:                                                    # each simplex turned or mirrored, the same way for all tasks
        for z in SYM:
            W = np.stack([V[0], V[1][a], V[2][z]]); w = W.argmax(1); N[0].append(K.rho(W).mean()); N[1].append(np.mean([[K.DIST[w[x, t], w[y, t]] for x, y in pr] for t in range(n)])); N[2].append(sum(len(set(w[:, t])) == 1 for t in range(n)))
    q["null"] = dict(rho=float(np.mean(N[0])), rho_p=float(np.mean(np.array(N[0]) >= N[0][0] - 1e-9)), distance=float(np.mean(N[1])), distance_p=float(np.mean(np.array(N[1]) <= N[1][0] + 1e-9)), exact=float(np.mean(N[2]))); return q


def interaction(V, B=1000):
    """reproducible size of the common effect and of the task-by-preference part"""
    I, c = K.dc(V); pr = [(0, 1), (0, 2), (1, 2)]; size = lambda A: float(np.mean([(A[x] * A[y]).mean() for x, y in pr])); root = lambda v: float(np.sign(v) * np.sqrt(abs(v))); n = V.shape[2]; s = size(I); r = np.random.default_rng(0); P = [(a, b) for a in itertools.permutations(range(n)) for b in itertools.permutations(range(n))] if n <= 3 else [(r.permutation(n), r.permutation(n)) for _ in range(B)]; N = [size(np.stack([I[0], I[1][:, list(a)], I[2][:, list(b)]])) for a, b in P]; co = float(np.mean([np.corrcoef(I[x].ravel(), I[y].ravel())[0, 1] for x, y in pr]))      # noqa: E731
    return dict(common=root(size(c)), interaction=root(s), raw_interaction=float(np.sqrt((I ** 2).mean())), correlation=co, p=float((np.sum(np.array(N) >= s - 1e-12) + (n > 3)) / (len(N) + (n > 3))), share=float(s / (s + size(c))) if s > 0 and size(c) > 0 else None)


def one(bud):
    k = K.keep(src, bud); short = bud in ("5 %", "10 %"); Q = dict(kept=[J["tasks"][i] for i in k]); base = {}
    for m in K.baselines(src) + ("P",):
        r = "heads" if m == "P" else K.bestrep(src, m, bud)
        if r is None:
            continue
        base[m] = r; V, T = K.L(src, m, r, bud); Q[f"{m}|{r}"] = dict(sel=f(V[:, 0, k]), test=f(T[:, 0, k]), seeds=len(T))
        if m == "P" and K.L(src, m, "enc", bud): Q["P|enc"] = dict(sel=f(K.L(src, m, "enc", bud)[0][:, 0, k]), test=f(K.L(src, m, "enc", bud)[1][:, 0, k]), seeds=len(T))      # noqa: E701
    for m in ("raw", "raw_clip", "untrained", "S", "vision", "text", "shared", "joint", "exp53__joint"):      # references
        c = {r: K.L(src, m, r, bud) for r in ("cat", "both", "both_clip", "heads", "enc", "h1", "h2")} if K.seeds(src, m) else {}; c = {r: q for r, q in c.items() if q}
        for r, q in c.items(): Q[f"{m}|{r}"] = dict(test=f(q[1][:, 0, k]), seeds=len(q[1]), reference=True)      # noqa: E701
    trained = [m for m in base if m != "P"]; Q["best_baseline"] = B0 = max(trained, key=lambda m: np.mean(Q[f"{m}|{base[m]}"]["test"])) if trained else None
    for m in K.STEER:
        for rep in ("heads", "enc") + (() if short else ("shared", "unique")):
            q = K.L(src, m, rep, bud)
            if q is None:
                continue
            V, T = q[0][..., k], q[1][..., k]; o = Q[f"{m}|{rep}"] = dict(sel=f(V), test=f(T), seeds=len(T))
            if len(T) < 3:
                continue
            o["policy"] = {h: f(K.loso(V, T, h)) for h in ("centroid", "global", "v1", "regional", "other", "random", "vertices", "hi", "lo")}; mt = T.mean(0); o["raw"] = dict(span=f(np.ptp(mt, axis=0)), best=f(mt.max(0) - mt[CEN]), worst=f(mt[CEN] - mt.min(0)), at_best=mt.argmax(0).tolist(), at_worst=mt.argmin(0).tolist()); o["global"] = K.common(V)
            if short:
                continue
            o["agreement"] = agreement(V)
            if len(k) > 2: o["interaction"] = interaction(V); o["interaction_test"] = interaction(T)      # noqa: E701,E702
            if rep == "heads" and len(K.BUD[bud]) == 2:             # sensitivity: choice made separately in every labelled subset and budget
                z = []
                for b2 in ("5 %", "10 %"):
                    for u in range(3 if src == "mm" else 5):
                        w = K.L(src, m, rep, b2, None, u); z.append(K.loso(w[0][..., k], w[1][..., k], "v1") - w[1][:, CEN][:, k])
                o["per_subset_gain"] = f(np.mean(z, 0))
    if short:
        return Q
    for m in ("A1", "54E"):                                          # intervals of the main comparisons, four heads
        q = K.L(src, m, "heads", bud); V, T = q[0][..., k], q[1][..., k]; pk = {h: picks(V, h) for h in ("centroid", "v1", "regional", "global")}; sc = {h: T[np.arange(3)[:, None], p, np.arange(len(k))] for h, p in pk.items()}; C = {h: sc[h] for h in sc}; ref = {"P": np.array(Q["P|heads"]["test"])} | ({"baseline": np.array(Q[f"{B0}|{base[B0]}"]["test"])} if B0 else {})
        if m == "54E":
            w = K.L(src, "A1", "heads", bud); wV, wT = w[0][..., k], w[1][..., k]; ap_ = {h: picks(wV, h) for h in ("centroid", "v1")}; ref |= {f"A1 {h}": wT[np.arange(3)[:, None], p, np.arange(len(k))] for h, p in ap_.items()}
        cmp = [("v1", "centroid"), ("regional", "centroid"), ("v1", "global"), ("regional", "global"), ("global", "centroid"), ("v1", "P"), ("centroid", "P"), ("v1", "baseline"), ("centroid", "baseline"), ("v1", "A1 v1"), ("centroid", "A1 centroid")]; full = lambda p: p if len(k) == len(J["tasks"]) else None      # noqa: E731
        cr = {} if src == "mm" else {h: K.correct(src, m, "heads", bud, p) for h, p in pk.items()} | {"P": K.correct(src, "P", "heads", bud, np.full((3, len(k)), CEN))} | ({"baseline": K.correct(src, B0, base[B0], bud, np.full((3, len(k)), CEN))} if B0 else {}) | ({f"A1 {h}": K.correct(src, "A1", "heads", bud, p) for h, p in ap_.items()} if m == "54E" else {})
        for x, y in cmp:
            a, b = C.get(x), C.get(y, ref.get(y))
            if a is None or b is None:
                continue
            d = a.mean(1) - b.mean(1); lo, hi = K.boot(src, a.mean(0) - b.mean(0) if src == "mm" else cr[x] - cr[y]); Q[f"diff|{m}|{x} - {y}"] = dict(mean=float(d.mean()), seeds=f(d), lo=lo, hi=hi, per_task=f(a.mean(0) - b.mean(0)))
    return Q


for m in ("P", "A1", "54E", "54B", "C1", "S", "raw", "untrained", *K.baselines(src)): K.seeds(src, m)      # loaded once, then shared by the workers      # noqa: E701
import multiprocessing as mp                                        # noqa: E402
with mp.get_context("fork").Pool(5) as p:
    BU = ("few", "all", "25 %", "5 %", "10 %"); J |= dict(zip(BU, p.map(one, BU, chunksize=1)))
os.makedirs(os.path.join(K.H, "tables", "json"), exist_ok=True); json.dump(J, open(os.path.join(K.H, "tables", "json", src.replace(":", "_") + ".json"), "w")); print("ok", src)
