"""Exp95 analysis (EXP95_PROTOCOL.md): genre-wise F1, AP, AUROC of every method, preferences, intervals. Selection functions of Exp69 imported unchanged.   python3 ana95.py   -> tables/exp95.json. Methods whose scores are absent are left out"""
import functools, json, math, os, sys      # noqa: E401

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp69_unified_heads")]; sys.argv = ["x", "none"]; import criteria69 as C      # noqa: E402,E702
K, GPU, B = C.K, "cuda", 1000; D = os.path.join(K.X, "exp95"); os.makedirs(os.path.join(H, "tables"), exist_ok=True); S = (42, 43, 44); M = np.mean
NAME = {"shared": "CLIP-style", "GMC": "GMC", "CrossSelf": "Cross+Self", "factorcl": "FactorCL", "comm": "CoMM", "DeCUR": "DeCUR", "FOCALnoTemp": "FOCAL-noTemp", "InfMasking": "InfMasking", "SimCLR": "SimCLR", "raw": "frozen inputs", "P": "P", "A1": "A1", "54E": "STEER"}; MAIN = [m for m in NAME if m not in ("SimCLR", "raw", "P", "A1", "54E")]; PROBES = ("R0", "R1", "R2", "U", "O"); METR = ("f1", "ap", "auc", "prec", "rec", "f1c"); VS = dict(R0="R0", R1="R0", R2="R2", U="U", O="O")      # validation scores of R1: the same fit as R0's search
F = {(m, s): os.path.join(D, f"{m}@{s}.npz") for m in NAME for s in S}; Z = {k: dict(np.load(f)) for k, f in F.items() if os.path.exists(f)}; z0 = Z["54E", 42]; CL = [str(c) for c in z0["classes"]]; G = len(CL); t_ = lambda a: torch.as_tensor(a, device=GPU, dtype=torch.float64)      # noqa: E731
YV, YT = t_(z0["y_valid"]), t_(z0["y_test"]); N = YT.shape[1]; W = t_(np.random.default_rng(69).multinomial(N, np.ones(N) / N, B)); assert all((z["y_test"] == z0["y_test"]).all() for z in Z.values()); MOD = [m for m in NAME if (m, 42) in Z]; seeds = lambda m: [s for s in S if (m, s) in Z]; STEER = ("A1", "54E"); MAC, WEI = G, G + 1; TASK = CL + ["macro", "weighted"]      # noqa: E731
sv, st = YV.sum(1).cpu().numpy(), YT.sum(1).cpu().numpy()


def conf(y, p): tp, sp, sy = (y * p).sum(-1), p.sum(-1), y.sum(-1); return dict(f1=2 * tp / (sp + sy).clamp(min=1), prec=tp / sp.clamp(min=1), rec=tp / sy.clamp(min=1))      # noqa: E702
def threshold(y, v): return torch.stack([C_best(y[g], v[g]) for g in range(G)])      # noqa: E302


def C_best(y, s):
    """probe67.best_threshold"""
    v, o = s.sort(descending=True); c = y[o].cumsum(0); k = torch.arange(1, len(s) + 1, device=GPU); j = int((2 * c / (k + c[-1])).argmax()); return (v[j] + v[min(j + 1, len(s) - 1)]) / 2


def rank(y, s):
    o = s.argsort(-1, descending=True); t = torch.gather(y, 1, o); c = t.cumsum(1); k = torch.arange(1, s.shape[1] + 1, device=GPU); P = c[:, -1]; return dict(ap=(c / k * t).sum(1) / P.clamp(min=1), auc=1 - (((k - c) * t).sum(1)) / (P * (s.shape[1] - P)).clamp(min=1))


def agg(x, w): return np.concatenate([x, [x.mean()], [(x * w).sum() / w.sum()]])      # noqa: E302


@functools.lru_cache(None)
def sc(m, s, pr, i):
    z = Z[m, s]; v, t = t_(z[VS[pr] + "_valid"][i]), t_(z[pr + "_test"][i]); return v, t, threshold(YV, v)


@functools.lru_cache(None)
def land(m, pr):
    """{rep: {measure: (selection, test)}}, arrays (seeds, preferences, 23 genres + macro + weighted)"""
    o = {}
    for r in dict.fromkeys(str(q) for q in Z[m, 42]["row_rep"]):
        A = {}
        for s in seeds(m):
            z = Z[m, s]; I = [i for i, q in enumerate(z["row_rep"]) if str(q) == r]; L = {k: ([], []) for k in METR}
            for i in I:
                v, t, h = sc(m, s, pr, i); a, b = conf(YV, (v > 0).double()) | rank(YV, v), conf(YT, (t > 0).double()) | rank(YT, t); a["f1c"], b["f1c"] = conf(YV, (v > h[:, None]).double())["f1"], conf(YT, (t > h[:, None]).double())["f1"]
                for k in METR: L[k][0].append(agg(100 * a[k].cpu().numpy(), sv)); L[k][1].append(agg(100 * b[k].cpu().numpy(), st))      # noqa: E701,E702
            for k in METR: [A.setdefault(k, ([], []))[j].append(L[k][j]) for j in (0, 1)]      # noqa: E701
        o[r] = {k: tuple(np.array(x) for x in v) for k, v in A.items()}
    return o


def rep(m, pr, k): L = land(m, pr); L = {r: v for r, v in L.items() if not (m == "raw" and r[:4] in ("post", "plot"))}; return max(L, key=lambda r: L[r][k][0][..., :G].mean()) if m not in STEER + ("P",) else "heads"      # noqa: E702


@functools.lru_cache(None)
def bs(m, s, pr, i, k):
    """(B, 23): the measure on resampled films"""
    v, t, h = sc(m, s, pr, i)
    if k in ("f1", "f1c", "prec", "rec"):
        p = (t > (h[:, None] if k == "f1c" else 0)).double(); tp, sp, sy = W @ (p * YT).T, W @ p.T, W @ YT.T; return (100 * {"f1": 2 * tp / (sp + sy).clamp(min=1), "prec": tp / sp.clamp(min=1), "rec": tp / sy.clamp(min=1)}["f1" if k == "f1c" else k]).cpu().numpy()
    o = []
    for g in range(G):
        a = t[g].argsort(descending=True); w, y = W[:, a], YT[g, a]; q = w * y; tp, c = q.cumsum(1), w.cumsum(1); P = tp[:, -1].clamp(min=1); o.append(((tp / c.clamp(min=1)) * q).sum(1) / P if k == "ap" else 1 - ((c - tp) * q).sum(1) / (P * (c[:, -1] - P)))
    return (100 * torch.stack(o, 1)).cpu().numpy()


SY = (W @ YT.T).cpu().numpy()


def boot(m, pr, k, r, P):
    """P (seeds, 25): preference of each seed and column -> (B, 25), mean of seeds"""
    o = 0; S_ = seeds(m)
    for j, s in enumerate(S_):
        I = [i for i, q in enumerate(Z[m, s]["row_rep"]) if str(q) == r]; f = lambda p: bs(m, s, pr, I[p if len(I) > 1 else 0], k); u = np.zeros((B, G + 2)); pj = np.asarray(P[j])      # noqa: E731
        for p in set(pj[:G].tolist()): u[:, :G][:, pj[:G] == p] = f(int(p))[:, pj[:G] == p]      # noqa: E701
        a = f(int(pj[MAC])) if pj[MAC] >= 0 else u[:, :G]; b = f(int(pj[WEI])) if pj[WEI] >= 0 else u[:, :G]; u[:, MAC] = a.mean(1); u[:, WEI] = (b * SY).sum(1) / SY.sum(1); o = o + u
    return o / len(S_)


def score(T, P):
    """test scores at P (seeds, 25); -1 in an aggregate column: aggregate of the genres, each at its own preference"""
    o = C.at(T, np.maximum(P, 0))
    for c, w in ((MAC, np.ones(G)), (WEI, st)):
        for j in range(len(o)):
            if P[j][c] < 0: o[j, c] = (o[j, :G] * w).sum() / w.sum()      # noqa: E701
    return o


def rules(V):
    """preferences of each left-out seed under the strategies"""
    v = C.picks(V, "v1"); own = v.copy(); own[:, [MAC, WEI]] = -1; gm, gw = (np.repeat(v[:, [c]], G + 2, 1) for c in (MAC, WEI)); gm[:, WEI] = v[:, WEI]; gw[:, MAC] = v[:, MAC]; return dict(genre=own, globalmacro=gm, globalweighted=gw, centroid=np.full(v.shape, K.CEN))


def holm(p):
    p = np.asarray(p); o = p.argsort(); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return q


def against(x, bx, m, pr, k):
    r = rep(m, pr, k); T = land(m, pr)[r][k][1]; P0 = np.zeros((len(T), G + 2), int); y = T[:, 0] if m not in STEER else None; by = boot(m, pr, k, r, P0); d = x - (y if y.shape == x.shape else y.mean(0)); e = bx - by; mu = d.mean(0); se = e.std(0); p = np.array([math.erfc(abs(a) / max(b, 1e-12) / 2 ** .5) for a, b in zip(mu, se)]); h = holm(p[:G]); ci = C.iv(bx, by); n = (d > 0).sum(0)
    return dict(rep=r, mean=mu.tolist(), seeds=d.T.tolist(), ci=ci, favour=n.tolist(), p=p.tolist(), holm=h.tolist(), supported=[bool(h[g] < .05 and mu[g] > 0 and n[g] == len(d)) for g in range(G)], worse=[bool(h[g] < .05 and mu[g] < 0 and n[g] == 0) for g in range(G)], word=["better" if ci[g][0] > 0 and min(d[:, g]) > 0 else "worse" if ci[g][1] < 0 and max(d[:, g]) < 0 else "level" for g in range(G + 2)])


def main():
    R = dict(genres=CL, tasks=TASK, positives_test=st.tolist(), positives_valid=sv.tolist(), models={m: NAME[m] for m in MOD}, prefs=[K.nm(p) for p in range(K.NP)], land={}, steer={}, gap={}, base={}, check={})
    for m in MOD:      # identities and agreement with the stored scores
        c = np.concatenate([Z[m, s]["check"] for s in seeds(m)]); R["check"][m] = np.nanmax(np.abs(c), 0).tolist() if not np.isnan(c).all() else None
    for pr in PROBES:
        for m in MOD:
            L = land(m, pr)
            for k in METR:
                if m not in STEER: r = rep(m, pr, k); R["base"][f"{m}|{pr}|{k}"] = dict(rep=r, seeds=L[r][k][1][:, 0].tolist(), all={q: v[k][1][:, 0].mean(0).tolist() for q, v in L.items()})      # noqa: E701,E702
        for m in STEER:
            for k in METR:
                V, T = land(m, pr)["heads"][k]; R["land"][f"{m}|{pr}|{k}"] = dict(sel=V.tolist(), test=T.tolist())
                if k in ("prec", "rec"): continue      # noqa: E701      never used for a choice
                P = rules(V); hi, lo = C.picks(V, "hi"), C.picks(V, "lo"); x = {h: score(T, p) for h, p in P.items()}; bx = {h: boot(m, pr, k, "heads", p) for h, p in P.items()}; span = C.at(T, hi) - C.at(T, lo); sc_ = C.iv(boot(m, pr, k, "heads", hi), boot(m, pr, k, "heads", lo)); rg, inf = K.reg(V); rho = K.rho(V); best = V.argmax(1); ver = []
                for g in range(G + 2):
                    near = all(K.DIST[a, e] <= .25 + 1e-9 for a in best[:, g] for e in best[:, g]); ver.append(["yes" if span[:, g].min() > 0 and sc_[g][0] > 0 else "no" if span[:, g].mean() <= 0 else "inconclusive", "yes" if rho[g] >= .5 and inf[g]["state"] != "flat" else "no" if rho[g] < .5 and not near else "inconclusive"])
                o = dict(score={h: v.tolist() for h, v in x.items()}, gain={f"{a}-{b}": dict(mean=(x[a] - x[b]).mean(0).tolist(), seeds=(x[a] - x[b]).T.tolist(), ci=C.iv(bx[a], bx[b])) for a, b in (("genre", "centroid"), ("genre", "globalmacro"), ("genre", "globalweighted"), ("globalmacro", "centroid"), ("globalweighted", "centroid"))}, span=span.T.tolist(), span_ci=sc_, best=best.T.tolist(), v1=K.v1(V).tolist(), regional=rg.tolist(), state=[i["state"] for i in inf], rho=rho.tolist(), verdict=ver); R["steer"][f"{m}|{pr}|{k}"] = o
                if m == "54E":
                    for h in P:
                        for c in MOD:
                            if c not in STEER: R["gap"][f"{pr}|{k}|{h}|{c}"] = against(x[h], bx[h], c, pr, k)      # noqa: E701
                if pr == "R0" and k in ("f1", "ap", "auc"):      # other measures at the same chosen preference
                    o["at"] = {q: score(land(m, pr)["heads"][q][1], P["genre"]).tolist() for q in METR}
            print(m, pr, flush=True)
    json.dump(R, open(os.path.join(H, "tables", "exp95.json"), "w")); return R


if __name__ == "__main__": main()      # noqa: E701
