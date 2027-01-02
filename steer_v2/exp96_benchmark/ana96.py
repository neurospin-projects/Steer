"""Exp96 analysis of Vision & Touch: eval96.py files -> tables/vt.json.   python3 ana96.py [folder of the eval files]
Every rule is that of Exp69 / Exp95: V1 consensus, regional consensus, rank correlation, span on the left-out seed, paired bootstrap (here over the 30 test trajectories), Holm. Higher is better everywhere: balanced accuracy, or 100 R2 (mean over outputs)"""
import json, math, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K; import criteria69 as C      # noqa: E402,E702
E = (sys.argv + [os.path.join(H, "..", "..", "icml_outputs", "exp96", "eval")])[1]; S, B = (42, 43, 44), 2000; CLS, REG = ("contact1", "contact10"), ("ee1", "disp10", "force10", "flow10"); TK = CLS + REG; EXT = ("shared", "CrossSelf", "GMC", "FactorCL", "CoMM", "DeCUR", "FOCALnoTemp", "InfMasking"); CTRL = ("SimCLR", "P", "A1", "untrained", "raw"); Z = {}


def load(ds, m, s):
    if (ds, m, s) not in Z:
        f = os.path.join(E, ds, f"{m}@{s}.npz"); Z[ds, m, s] = dict(np.load(f)) if os.path.exists(f) else None
    return Z[ds, m, s]


def have(ds, m): return [s for s in ((0,) if m == "raw" else S) if load(ds, m, s) is not None]


def stats(z, rep, draw, sp, k):
    """sufficient statistics per trajectory: (preferences, trajectories, ...) in the order of the grid of Exp69"""
    p, y, g = z[f"{rep}/{draw}/{sp}/{k}"], z[f"y/{sp}/{k}"], np.unique(z[f"group/{sp}"], return_inverse=True)[1]; n = g.max() + 1; o = [int(np.abs(z["grid"] - q).sum(1).argmin()) for q in K.PF] if len(p) > 1 else [0]; p = p[o]; sm = lambda a: np.stack([np.bincount(g, a[:, j], n) for j in range(a.shape[1])], 1)      # noqa: E731
    if k in CLS: t = y[:, 0] > .5; ok = (p > 0) == t; return np.stack([np.stack([np.bincount(g, q & t, n), np.bincount(g, t, n), np.bincount(g, q & ~t, n), np.bincount(g, ~t, n)], 1) for q in ok]).astype(float)      # noqa: E702
    a = np.concatenate([np.ones((len(y), 1)), y, y * y], 1); c = sm(a); return np.stack([np.concatenate([sm((q - y) ** 2), c], 1) for q in p.astype(float)])


def value(T, k, what="score"):
    """T (..., statistics) summed over trajectories"""
    if k in CLS: return 50 * (T[..., 0] / T[..., 1] + T[..., 2] / T[..., 3]) if what == "score" else 100 * (T[..., 0] + T[..., 2]) / (T[..., 1] + T[..., 3])      # noqa: E701
    q = (T.shape[-1] - 1) // 3; e, n, y, yy = T[..., :q], T[..., q:q + 1], T[..., q + 1:2 * q + 1], T[..., 2 * q + 1:]; r = 1 - e / (yy - y * y / n); return 100 * r.mean(-1) if what == "score" else 100 * r if what == "outputs" else 1e4 * (e / n).mean(-1)


W = np.random.default_rng(69).multinomial(30, np.ones(30) / 30, B).astype(float); CACHE = {}


def L(ds, m, rep, draw="all"):
    """-> validation and test landscapes (seeds, preferences, targets), bootstrap of the test (seeds, preferences, targets, draws). ten: mean over the 5 draws of 10 % of the labels"""
    key = (ds, m, rep, draw)
    if key not in CACHE:
        o = [[], [], []]
        for s in have(ds, m):
            z = load(ds, m, s); D = ["all"] if draw == "all" else [f"ten{j}" for j in range(5)]
            if f"{rep}/{D[0]}/test/contact1" not in z: CACHE[key] = None; return None      # noqa: E701,E702
            f = lambda sp, fn: np.stack([np.mean([fn(stats(z, rep, d, sp, k), k) for d in D], 0) for k in TK], 1); o[0].append(f("valid", lambda T, k: value(T.sum(1), k))); o[1].append(f("test", lambda T, k: value(T.sum(1), k))); o[2].append(f("test", lambda T, k: value(np.einsum("bt,pts->pbs", W, T), k)))      # noqa: E731
        CACHE[key] = tuple(np.array(v) for v in o)
    return CACHE[key]


def reps(ds, m): z = load(ds, m, have(ds, m)[0]); return [r for r in ("heads", "cat", "r", "u", "enc", "m1", "m2", "h1", "h2") if f"{r}/all/test/contact1" in z]      # noqa: E702
def best(ds, m, draw="all"):
    """representation of each target: fixed four heads for STEER, A1 and P; otherwise the best on validation among the joint ones"""
    if m in ("54E", "A1", "P", "untrained"): return ["heads" if m != "untrained" else "enc"] * len(TK)      # noqa: E701
    c = [r for r in reps(ds, m) if r in ("cat", "r", "u", "enc")]; v = np.array([L(ds, m, r, draw)[0][:, 0].mean(0) for r in c]); return [c[i] for i in v.argmax(0)]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); h = np.empty(len(p)); h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return h


def rules(V):
    j = range(len(V)); A = [V[[k for k in j if k != i]] for i in j]; n = V.shape[2]; return dict(own=np.array([K.v1(a) for a in A]), regional=np.array([K.reg(a)[0] for a in A]), common=np.array([[K.common(a[:, :, use])] * n for a in A]), centroid=np.full((len(V), n), K.CEN), R=np.full((len(V), n), K.R), U1=np.full((len(V), n), K.U1), U2=np.full((len(V), n), K.U2), hi=C.picks(V, "hi"), lo=C.picks(V, "lo"))


def at(T, P): return C.at(T, P)
def bt(X, P): return np.mean([X[j, P[j], np.arange(X.shape[2])] for j in range(len(X))], 0)                       # (targets, draws), mean over seeds


OUT = dict(tasks=TK, grid=K.PF.tolist(), ds={})
for ds in ("vtf", "vtp"):
    if len(have(ds, "54E")) < 2: print("STEER incomplete on", ds); continue      # noqa: E701,E702
    use = [i for i, k in enumerate(TK) if not (ds == "vtp" and k == "ee1")]; D = OUT["ds"][ds] = dict(use=use, methods={}, steer={}, against={}, usefulness={})
    for draw in ("all", "ten"):
        for m in ("54E", "A1"):
            if len(have(ds, m)) < 2: continue      # noqa: E701
            V, T, X = L(ds, m, "heads", draw); P = rules(V); x = {h: at(T, p) for h, p in P.items()}; b = {h: bt(X, p) for h, p in P.items()}; span = x["hi"] - x["lo"]; ci = C.iv(b["hi"].T, b["lo"].T); rg, inf = K.reg(V); rho = K.rho(V); top = V.argmax(1)
            ok = [dict(steering=bool(span[:, t].min() > 0 and ci[t][0] > 0), preference=bool(rho[t] >= .5 and inf[t]["state"] != "flat")) for t in range(len(TK))]
            D["steer"][f"{m}/{draw}"] = dict(score={h: v.tolist() for h, v in x.items()}, validation=V.mean(0).tolist(), validation_seeds=V.tolist(), test=T.mean(0).tolist(), test_seeds=T.tolist(), top=top.tolist(), v1=K.v1(V).tolist(), regional=rg.tolist(), state=[i["state"] for i in inf], rho=rho.tolist(), span=span.tolist(), span_ci=ci, verdict=ok, common=K.common(V[:, :, use]), gain={f"{p}-{q}": dict(mean=(x[p] - x[q]).mean(0).tolist(), seeds=(x[p] - x[q]).tolist(), ci=C.iv(b[p].T, b[q].T)) for p, q in (("own", "common"), ("own", "centroid"), ("common", "centroid"), ("regional", "centroid"))})
            if m == "54E": keep = x, b      # noqa: E701
        for m in EXT + CTRL:
            if not have(ds, m) or m == "A1": continue      # noqa: E701
            r = best(ds, m, draw); q = [L(ds, m, a, draw) for a in r]; t = range(len(TK)); xs = np.stack([q[i][1][:, K.CEN if q[i][1].shape[1] > 1 else 0, i] for i in t], 1); bx = np.stack([q[i][2][:, 0, i].mean(0) for i in t]); D["methods"][f"{m}/{draw}"] = dict(rep=r, seeds=xs.tolist(), mean=xs.mean(0).tolist())
            for how in ("own", "common", "centroid"):
                d = keep[0][how] - (xs if len(xs) == len(keep[0][how]) else xs.mean(0)); e = keep[1][how] - bx; se = e.std(1); D["against"][f"{m}/{draw}/{how}"] = dict(mean=d.mean(0).tolist(), seeds=d.tolist(), ci=np.quantile(e, [.025, .975], 1).T.tolist(), p=[math.erfc(abs(a) / max(s, 1e-12) / 2 ** .5) for a, s in zip(d.mean(0), se)])
    # usefulness of each modality, without STEER: raw inputs and encoders trained alone (SimCLR)
    for n, m, r in (("raw", "raw", ("m1", "m2")), ("SimCLR", "SimCLR", ("h1", "h2"))):
        if have(ds, m): D["usefulness"][n] = [L(ds, m, a)[1][:, 0].mean(0).tolist() for a in r]      # noqa: E701
    D["blocks"] = {m: {r: L(ds, m, r)[1][:, K.CEN if m in ("54E", "A1") else 0].mean(0).tolist() for r in reps(ds, m)} for m in EXT + CTRL + ("54E",) if have(ds, m)}
    # the released metric: mean squared error x 1e4 and R2 of each output of the next position; ordinary accuracy of contact
    D["ee1"] = {}
    for m in EXT + CTRL + ("54E",):
        if not have(ds, m): continue      # noqa: E701
        i = TK.index("ee1"); r = "heads" if m in ("54E", "A1") else best(ds, m)[i]; pr = rules(L(ds, m, "heads")[0])["own"][:, i] if m in ("54E", "A1") else [0] * 3; q = [stats(load(ds, m, s), r, "all", "test", "ee1")[pr[j]].sum(0) for j, s in enumerate(have(ds, m))]; D["ee1"][m] = dict(mse=[float(value(v, "ee1", "mse")) for v in q], r2=np.mean([value(v, "ee1", "outputs") for v in q], 0).tolist())
for key in {k for D in OUT["ds"].values() for k in D["against"]}:                # Holm over every target of both configurations, one opponent at a time
    c = [(ds, t) for ds, D in OUT["ds"].items() if key in D["against"] for t in D["use"]]; h = holm([OUT["ds"][ds]["against"][key]["p"][t] for ds, t in c])
    for (ds, t), v in zip(c, h):
        a = OUT["ds"][ds]["against"][key]; s = np.array(a["seeds"])[:, t]; a.setdefault("holm", [None] * len(TK))[t] = float(v); a.setdefault("word", [None] * len(TK))[t] = "higher, supported" if v < .05 and s.min() > 0 else "lower, supported" if v < .05 and s.max() < 0 else "not separated"
# preference against usefulness
pt = [(ds, k, OUT["ds"][ds]["usefulness"][n][0][i] - OUT["ds"][ds]["usefulness"][n][1][i], n, K.PF[OUT["ds"][ds]["steer"]["54E/all"]["v1"][i]]) for ds, D in OUT["ds"].items() for n in D["usefulness"] for i, k in enumerate(TK) if i in D["use"]]; rk = lambda v: np.argsort(np.argsort(v)); OUT["modality"] = {}      # noqa: E731
for n in ("raw", "SimCLR"):
    q = [p for p in pt if p[3] == n]
    if len(q) > 3:
        from scipy.stats import spearmanr
        a, b = np.array([p[2] for p in q]), np.array([p[4][1] - p[4][2] for p in q]); r = spearmanr(a, b)[0]; g = np.random.default_rng(0); nul = np.array([spearmanr(a, g.permutation(b))[0] for _ in range(5000)]); OUT["modality"][n] = dict(points=[(p[0], p[1], float(p[2]), float(p[4][1] - p[4][2]), float(p[4][0])) for p in q], rho=float(r), p=float((np.abs(nul) >= abs(r) - 1e-12).mean()))
json.dump(OUT, open(os.path.join(H, "tables", "vt.json"), "w"))
for ds, D in OUT["ds"].items():
    s = D["steer"]["54E/all"]; print("##", ds, "common", K.nm(s["common"]))
    for i, k in enumerate(TK):
        f = lambda h: f"{np.mean(np.array(s['score'][h])[:, i]):.1f}"; ex = {m: D["methods"][f"{m}/all"]["mean"][i] for m in EXT + CTRL if f"{m}/all" in D["methods"]}; print(f"{k:9s} own {f('own')} common {f('common')} C {f('centroid')} R {f('R')} U1 {f('U1')} U2 {f('U2')} | V1 {K.nm(s['v1'][i])} {[K.nm(t[i]) for t in s['top']]} {s['state'][i]} rho {s['rho'][i]:.2f} span {np.mean(s['span'], 0)[i]:.1f} {s['verdict'][i]} |", {a: round(b, 1) for a, b in ex.items()})
print(OUT["modality"] and {k: (round(v["rho"], 2), round(v["p"], 3)) for k, v in OUT["modality"].items()})
