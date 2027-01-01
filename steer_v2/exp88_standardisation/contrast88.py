"""Paired contrasts between models with the scoring functions of Exp69/78 (lib88.py).   python3 contrast88.py 88|86|87 <output folder> source ...     -> <output folder>/contrast_<source>.json
Quantities: centroid, v1 (consensus of two seeds applied to the third), regional (the same with the regional consensus), mean16 (mean of the 16 preferences), span (best minus worst preference of two seeds, on the third). Models without steering: their single value, span absent.
Every contrast: difference per seed, 95 % t interval over the three seeds, 95 % bootstrap interval over the test units (MM-IMDb: genres for the mean AP, films for F1). Main readout: four heads; encoders beside it."""
import json, os, sys      # noqa: E401

import numpy as np
from scipy import stats

import lib88 as B8
K = B8.K; which, out, src = sys.argv[1], sys.argv[2], sys.argv[3:]; G = B8.install({"88": B8.EXP88, "86": B8.EXP86, "87": B8.EXP87}[which]); C = G.C; os.makedirs(out, exist_ok=True); M = np.mean
CON = {"88": {"54E-PrefStd - 54E": {"54E_PrefStd": 1, "54E": -1}, "54E-PrefStd - 54E-FixedStd": {"54E_PrefStd": 1, "54E_FixedStd": -1}, "54E-PrefStd - A1-PrefStd": {"54E_PrefStd": 1, "A1_PrefStd": -1}, "P-Std - P": {"P_Std": 1, "P": -1}, "A1-PrefStd - A1": {"A1_PrefStd": 1, "A1": -1}, "54E-FixedStd - 54E": {"54E_FixedStd": 1, "54E": -1}, "54E-PrefStd - P-Std": {"54E_PrefStd": 1, "P_Std": -1}, "54E-PrefStd - P": {"54E_PrefStd": 1, "P": -1}, "54E-PrefStd - A1": {"54E_PrefStd": 1, "A1": -1}, "54E - A1": {"54E": 1, "A1": -1}},
       "86": {"negatives without penalty: A1 - A1-standard": {"A1": 1, "A1std": -1}, "negatives with penalty: 54E - 54E-standard": {"54E": 1, "54Estd": -1}, "penalty with conditional negatives: 54E - A1": {"54E": 1, "A1": -1}, "penalty with ordinary negatives: 54E-standard - A1-standard": {"54Estd": 1, "A1std": -1}, "interaction: (54E - 54E-standard) - (A1 - A1-standard)": {"54E": 1, "54Estd": -1, "A1": -1, "A1std": 1}, "A1-standard - P": {"A1std": 1, "P": -1}, "54E-standard - P": {"54Estd": 1, "P": -1}},
       "87": {"A1-delayed - A1": {"A1delayed": 1, "A1": -1}, "54E-delayed - 54E": {"54Edelayed": 1, "54E": -1}, "54E-delayed - A1-delayed": {"54Edelayed": 1, "A1delayed": -1}, "interaction": {"54Edelayed": 1, "54E": -1, "A1delayed": -1, "A1": 1}, "A1-delayed - P": {"A1delayed": 1, "P": -1}, "54E-delayed - P": {"54Edelayed": 1, "P": -1}}}[which]
EXT = ("SimCLR", "FactorCL", "CoMM", "CLIP", "GMC", "comm", "factorcl", "shared"); ST = [m for m in G.MODELS]; NM = {"comm": "CoMM", "factorcl": "FactorCL", "shared": "CLIP-style", "CLIP": "CLIP-style"}


def t95(d): d = np.asarray(d, float); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5 if len(d) > 1 else np.nan; return [float(d.mean() - h), float(d.mean() + h)]      # noqa: E702


def policies(V):
    reg = np.array([K.reg(V[[k for k in range(len(V)) if k != j]])[0] for j in range(len(V))]); return {"centroid": np.full((len(V), V.shape[2]), K.CEN), "v1": C.picks(V, "v1"), "regional": reg, "hi": C.picks(V, "hi"), "lo": C.picks(V, "lo")}


for s in src:
    S = G.extend(C.Released(s) if s == "mm:general" else C.MM(s) if s == "mm" else C.AV(s) if s == "av" else C.Real(s)); J = dict(source=s, tasks=S.tasks, budgets={}); light = s == "mm"      # mm: bootstrap of the mean over genres only
    def boot(m, r, b, P):      # noqa: E306
        if not light: return S.boot(m, r, b, P)      # noqa: E701
        k = K.keep("mm", b); g = S.gw(b); return np.mean([g @ S.q[m, d]["test_ap"][list(S.rows(m, d, r, int(np.ravel(P[j])[-1]), b))].mean(0)[k] for j, d in enumerate(x for x in K.S if (m, x) in S.q)], 0)[:, None]
    for b in S.bud:
        F, BT = {}, {}
        for m in sorted({m for c in CON.values() for m in c} | set(ST)):
            for rep in ("heads", "enc"):
                q = S.L(m, rep, b)
                if q is None: continue      # noqa: E701
                V, T = q; n = (m, rep)
                if T.shape[1] == 1: x = T[:, 0]; bb = boot(m, rep, b, np.full((len(T), T.shape[2]), K.CEN)); F[n] = {h: x for h in ("centroid", "v1", "regional", "mean16")}; BT[n] = {h: bb for h in F[n]}; continue      # noqa: E701,E702
                P = policies(V); F[n] = {h: C.at(T, p) for h, p in P.items()}; BT[n] = {h: boot(m, rep, b, p) for h, p in P.items()}; F[n]["mean16"] = T.mean(1); BT[n]["mean16"] = np.mean([boot(m, rep, b, np.full((len(T), T.shape[2]), p)) for p in range(K.NP)], 0) if s != "mm:general" else None
                for D in (F[n], BT[n]): D["span"] = D.pop("hi") - D.pop("lo")      # noqa: E701
        base = {}
        for m in S.models:
            if m not in EXT: continue      # noqa: E701
            c = {r: S.L(m, r, b) for r in C.BR}; c = {r: q for r, q in c.items() if q is not None and q[0].shape[1] == 1 and not (m in ("SimCLR", "shared") and r == "heads")}
            if c: r = max(c, key=lambda r: np.nanmean(c[r][0])); base[NM.get(m, m)] = (c[r][1][:, 0], boot(m, r, b, np.full((len(c[r][1]), c[r][1].shape[2]), K.CEN)), r)      # noqa: E701,E702
        res, nt = {}, len(S.tasks); idx = [nt - 1] if light else range(nt)

        def rec(d, bt, t): i = None if bt is None else np.quantile(bt[:, 0 if light else t], [.025, .975]).tolist(); sg = "positive" if min(d) > 0 else "negative" if max(d) < 0 else "mixed"; return dict(seeds=[float(x) for x in d], mean=float(M(d)), t=t95(d), boot=i, sign=sg, boot_supported=bool(i and sg != "mixed" and i[0] * i[1] > 0), t_supported=bool(sg != "mixed" and np.prod(t95(d)) > 0))      # noqa: E702
        for rep in ("heads", "enc"):
            for n, co in CON.items():
                if any((m, rep) not in F for m in co): continue      # noqa: E701
                for h in ("centroid", "v1", "regional", "mean16", "span"):
                    if any(h not in F[m, rep] for m in co): continue      # noqa: E701
                    d = sum(w * F[m, rep][h] for m, w in co.items()); bt = None if any(BT[m, rep][h] is None for m in co) else sum(w * BT[m, rep][h] for m, w in co.items())
                    for t in idx: res[f"{rep}|{n}|{h}|{S.tasks[t]}"] = rec(d[:, t], bt, t)      # noqa: E701
        for m in ST + list(G.PLAIN):
            if (m, "heads") not in F: continue      # noqa: E701
            for t in idx:
                for k, (x, bb, r) in base.items():
                    for h in ("centroid", "v1", "regional"): x3 = x if len(x) == 3 else np.repeat(x.mean(0)[None], 3, 0); res[f"heads|{m} - {k}|{h}|{S.tasks[t]}"] = rec((F[m, "heads"][h] - x3)[:, t], BT[m, "heads"][h] - bb, t)      # noqa: E701,E702
                top = max(base, key=lambda k: base[k][0][:, t].mean()); res[f"strongest|{S.tasks[t]}"] = top
        J["budgets"][b] = dict(contrasts=res, scores={f"{m}|{rep}": {h: v.tolist() for h, v in q.items()} for (m, rep), q in F.items()}, baselines={k: dict(rep=r, seeds=x.tolist()) for k, (x, bb, r) in base.items()})
    json.dump(J, open(os.path.join(out, f"contrast_{s.replace(':', '_')}.json"), "w")); print("done", s, flush=True)
