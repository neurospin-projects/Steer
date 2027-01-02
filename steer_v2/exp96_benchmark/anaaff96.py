"""Exp96, MOSI, UR-FUNNY, MUsTARD with the released probe: affect96.py files -> tables/affect.json.   python3 anaaff96.py
Two metrics: class-averaged accuracy (what the released CoMM / InfMasking probe calls acc1) and ordinary accuracy (used for the rows of FactorCL's paper). Preference and representation chosen on validation, class-averaged accuracy; STEER: V1 consensus of the two other seeds. Bootstrap: videos (MOSI), samples otherwise"""
import json, math, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K; import criteria69 as C      # noqa: E402,E702
E = os.path.join(H, "..", "..", "icml_outputs", "exp96", "affect"); DS = ("mosi", "humor", "sarcasm"); M = ("shared", "CrossSelf", "GMC", "FactorCL", "CoMM", "DeCUR", "FOCALnoTemp", "InfMasking", "InfMaskingBest", "SimCLR", "P", "A1", "raw", "untrained"); B, OUT = 2000, {}


def acc(p, y, w=None):
    """p (preferences, n) -> class-averaged, ordinary; w (draws, n): bootstrap -> (preferences, draws)"""
    ok, t = (p == y[None]).astype(float), y == 1; w = np.ones((1, len(y))) if w is None else w; a, b = (ok * t) @ w.T / (w @ t), (ok * ~t) @ w.T / (w @ ~t); return 50 * (a + b), 100 * (ok @ w.T) / w.sum(1)


for ds in DS:
    z = np.load(os.path.join(E, ds + ".npz"), allow_pickle=True); y = {s: z[f"y/{s}"] for s in ("valid", "test")}; g = z["group/test"] if ds == "mosi" else np.arange(len(y["test"])); r = np.random.default_rng(69); w = r.multinomial(g.max() + 1, np.ones(g.max() + 1) / (g.max() + 1), B)[:, g].astype(float)

    def land(m, rep):
        """(seeds, 16 or 1, 1) validation; test class-averaged, ordinary; bootstraps"""
        S = [s for s in ((0,) if m in ("raw", "untrained") else (42, 43, 44)) if f"{m}/{s}/{rep}/test" in z.files]; o = [[], [], [], [], []]
        for s in S:
            pr = list(z[f"{m}/{s}/prefs"]); ix = [0] if len(pr) == 1 else [next(i for i, n in enumerate(pr) if K.pref(n) == p) for p in range(K.NP)]; v, t = z[f"{m}/{s}/{rep}/valid"][ix], z[f"{m}/{s}/{rep}/test"][ix]; a, b = acc(t, y["test"]); c, d = acc(t, y["test"], w); [q.append(x) for q, x in zip(o, (acc(v, y["valid"])[0], a, b, c, d))]
        return [np.array(q) for q in o]
    D = OUT[ds] = dict(n={s: len(v) for s, v in y.items()}, share={s: float(v.mean()) for s, v in y.items()}, units=int(g.max() + 1), methods={}, against={}); R = {m: [q for q in ("heads", "cat", "r", "u", "enc") if any(f"{m}/{s}/{q}/test" in z.files for s in (0, 42))] for m in M + ("54E",)}
    V, a, b, ca, cb = land("54E", "heads"); P = dict(own=C.picks(V, "v1"), centroid=np.full((3, 1), K.CEN), hi=C.picks(V, "hi"), lo=C.picks(V, "lo")); st = {h: (C.at(a, p)[:, 0], C.at(b, p)[:, 0], np.mean([ca[j, p[j, 0]] for j in range(3)], 0), np.mean([cb[j, p[j, 0]] for j in range(3)], 0)) for h, p in P.items()}; sp = st["hi"][0] - st["lo"][0]
    D["steer"] = dict(balanced={h: v[0].tolist() for h, v in st.items()}, ordinary={h: v[1].tolist() for h, v in st.items()}, v1=K.nm(K.v1(V)[0]), picks=[K.nm(q) for q in V.argmax(1)[:, 0]], rho=float(K.rho(V)[0]), span=sp.tolist(), span_ci=np.quantile(st["hi"][2] - st["lo"][2], [.025, .975]).tolist(), landscape=a.mean(0)[:, 0].tolist(), best_possible_on_test=float(a[:, :, 0].max(1).mean()))
    for m in M:
        L = {q: land(m, q) for q in R[m]}
        if not L: continue      # noqa: E701
        q = "heads" if m in ("A1", "P") else max(L, key=lambda k: L[k][0][:, 0].mean()); V_, a, b, ca, cb = L[q]; p = C.picks(V_, "v1") if m == "A1" else np.zeros((len(a), 1), int); x, o = C.at(a, p)[:, 0], C.at(b, p)[:, 0]; bx = np.mean([ca[j, p[j, 0]] for j in range(len(a))], 0); D["methods"][m] = dict(rep=q, balanced=x.tolist(), ordinary=o.tolist())
        d = st["own"][0] - (x if len(x) == 3 else x.mean()); e = st["own"][2] - bx; D["against"][m] = dict(mean=float(d.mean()), seeds=d.tolist(), ci=np.quantile(e, [.025, .975]).tolist(), p=math.erfc(abs(d.mean()) / max(e.std(), 1e-9) / 2 ** .5))
for m in M:
    c = [d for d in DS if m in OUT[d]["against"]]; p = np.array([OUT[d]["against"][m]["p"] for d in c]); o = np.argsort(p); h = np.empty(len(p)); h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    for d, v in zip(c, h): q = OUT[d]["against"][m]; q["holm"] = float(v); q["word"] = "higher, supported" if v < .05 and min(q["seeds"]) > 0 else "lower, supported" if v < .05 and max(q["seeds"]) < 0 else "not separated"      # noqa: E701,E702
json.dump(OUT, open(os.path.join(H, "tables", "affect.json"), "w"))
f = lambda v: f"{np.mean(v):.1f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.1f}"      # noqa: E731
for d, D in OUT.items():
    s = D["steer"]; print("##", d, D["n"], "positive", round(D["share"]["test"], 3), "STEER", {h: (f(s["balanced"][h]), f(s["ordinary"][h])) for h in ("own", "centroid")}, "V1", s["v1"], s["picks"], "rho", round(s["rho"], 2), "span", f(s["span"]), np.round(s["span_ci"], 1))
    for m, q in D["methods"].items(): print(f"   {m:15s}{q['rep']:6s} balanced {f(q['balanced'])} ordinary {f(q['ordinary'])} | STEER minus {D['against'][m]['mean']:+.1f} {np.round(D['against'][m]['ci'], 1)} {D['against'][m]['word']}")
