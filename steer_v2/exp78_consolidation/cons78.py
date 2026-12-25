"""Exp78: P, A1, 54E, Exp70 (E70), Exp71 (E71) against each other and the baselines, with the functions of Exp69 unchanged (criteria69.py: scores, choices on two seeds applied to the third, paired bootstrap).
python3 cons78.py tri mm:general mm av tri@test200      -> tables/json/<source>.json"""
import json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads"))
import criteria69 as C                                              # noqa: E402
import lib69 as K                                                   # noqa: E402

MODELS = ("A1", "54E", "E70", "E71"); OD = os.path.join(H, "tables", "json"); os.makedirs(OD, exist_ok=True); M = np.mean


def extend(S):
    """files of E70, E71 and GMC in the containers of MM-IMDb and AV-MNIST; CLIP and GMC (Exp79) added to the baselines"""
    S.models = tuple("shared" if m == "CLIP" and S.src not in ("tri", "av") else m for m in S.models) + ("GMC",)
    if isinstance(S, C.AV):
        for d in K.S:
            f = os.path.join(K.X, "exp72", "cells", f"GMC@{d}.npz")
            if os.path.exists(f): z = np.load(f); S.q["GMC", d] = dict(rows=json.loads(str(z["rows"])), pred=z["pred"], y=z["y"], g=np.unique(z["group"], return_inverse=True)[1])      # noqa: E701,E702
    if isinstance(S, C.MM):
        for m in ("E70", "E71", "GMC"):
            for d in K.S:
                f = os.path.join(K.X, "exp69", "mmscores", f"{m}@{d}.npz")
                if os.path.exists(f): z = np.load(f); S.q[m, d] = {k: z[k] for k in z.files}      # noqa: E701,E702
                g = os.path.join(K.X, "exp75", "mm", f"{m}@{d}.npz")      # scores69mm.py kept the released predictions of P, A1, 54E only; the same fits are in the files of Exp75 (identical for A1 and 54E)
                if m[0] == "E" and (m, d) in S.q and not len(S.q[m, d]["released_pred"]) and os.path.exists(g): z = np.load(g); i = np.flatnonzero(z["released_rep"] == "H"); S.q[m, d] |= {f"released_{k}": z[f"released_{k}"][i] for k in ("valid", "test", "pred", "pref")}      # noqa: E701,E702
    return S


def word(d, i): return "better" if i[0] > 0 and min(d) > 0 else "worse" if i[1] < 0 and max(d) < 0 else "level"


def run(src):
    S = extend(C.Released(src) if src == "mm:general" else C.MM(src) if src == "mm" else C.AV(src) if src == "av" else C.Real(src)); nt = len(S.tasks); out = dict(source=src, tasks=S.tasks, unit=S.unit, budgets={})
    for b in S.bud:
        base, sc, bt = {}, {}, {}
        for m in S.models:
            c = {r: S.L(m, r, b) for r in C.BR}; c = {r: q for r, q in c.items() if q is not None and q[0].shape[1] == 1 and not (m in ("SimCLR", "shared") and r == "heads")}      # its r heads were never trained
            if m == "P" and "heads" in c: base["P, four heads"] = ("P", "heads", c["heads"])      # noqa: E701
            if c: r = max(c, key=lambda r: np.nanmean(c[r][0])); base[C.NAME.get(m, m)] = (m, r, c[r])      # noqa: E701,E702
        for k, (m, r, q) in base.items(): sc[k] = q[1][:, 0]; bt[k] = S.boot(m, r, b, np.full((len(q[1]), nt), K.CEN))      # noqa: E701,E702
        res = {}
        for m in MODELS:
            for rep in ("heads", "enc"):
                q = S.L(m, rep, b) if not (rep == "enc" and src == "mm:general") else None
                if q is None or len(q[0]) < 2: continue      # noqa: E701
                V, T = q; P = {h: C.picks(V, h) for h in ("v1", "hi", "lo")}; P["cen"] = np.full(P["v1"].shape, K.CEN); s = {h: C.at(T, p) for h, p in P.items()}; bs = {h: S.boot(m, rep, b, p) for h, p in P.items()}; rg, inf = K.reg(V); n = m if rep == "heads" else m + " enc"; sc[n], bt[n] = s["v1"], bs["v1"]; sc[n + " centroid"], bt[n + " centroid"] = s["cen"], bs["cen"]
                res[n] = dict(seeds=[d for d in K.S][:len(V)], selection=V.tolist(), test=T.tolist(), score={h: v.tolist() for h, v in s.items()}, span=(s["hi"] - s["lo"]).T.tolist(), span_ci=C.iv(bs["hi"], bs["lo"]), up=(s["hi"] - s["cen"]).T.tolist(), up_ci=C.iv(bs["hi"], bs["cen"]), down=(s["cen"] - s["lo"]).T.tolist(), gain=(s["v1"] - s["cen"]).T.tolist(), gain_ci=C.iv(bs["v1"], bs["cen"]), best=V.argmax(1).T.tolist(), v1=K.v1(V).tolist(), regional=rg.tolist(), state=[i["state"] for i in inf], rho=K.rho(V).tolist())
        for n in list(res):
            for k in list(sc):
                if k.split()[0] == n.split()[0] or ("enc" in n) != ("enc" in k) and k.split()[0] in MODELS: continue      # noqa: E701
                x = sc[k]; d = sc[n] - (x if x.shape == sc[n].shape else x.mean(0)); i = C.iv(bt[n], bt[k]); res[n].setdefault("against", {})[k] = dict(mean=M(d, 0).tolist(), seeds=d.T.tolist(), ci=i, word=[word(d[:, t], i[t]) for t in range(nt)])
                if n + " centroid" in sc and k.endswith("centroid"): d = sc[n + " centroid"] - x; i = C.iv(bt[n + " centroid"], bt[k]); res[n].setdefault("centroid_against", {})[k] = dict(mean=M(d, 0).tolist(), seeds=d.T.tolist(), ci=i, word=[word(d[:, t], i[t]) for t in range(nt)])      # noqa: E701,E702
            r = res[n]; r["verdict"] = []
            for t in range(nt):
                sp, si = np.array(r["span"][t]), r["span_ci"][t]; bp = r["best"][t]; near = all(K.DIST[a, e] <= .25 + 1e-9 for a in bp for e in bp); r["verdict"].append(["yes" if sp.min() > 0 and si[0] > 0 else "no" if sp.mean() <= 0 else "inconclusive", "yes" if r["rho"][t] >= .5 and r["state"][t] != "flat" else "no" if r["rho"][t] < .5 and not near else "inconclusive"])
        kp = list(range(nt)) if src != "mm" else [int(i) for i in K.keep("mm", b)] + [nt - 1]; out["budgets"][b] = dict(baselines={k: dict(rep=r, seeds=q[1][:, 0].tolist()) for k, (m, r, q) in base.items()}, models=res, kept=kp)
        for n, r in res.items(): print(src, b, n, [(S.tasks[t][:14], round(M(r["score"]["cen"], 0)[t], 1), round(M(r["score"]["v1"], 0)[t], 1), "span", round(M(r["span"][t]), 1), K.nm(r["v1"][t]), *r["verdict"][t]) for t in kp][-3:], flush=True)      # noqa: E701
    json.dump(out, open(os.path.join(OD, src.replace(":", "_") + ".json"), "w"))


if __name__ == "__main__":
    [run(s) for s in sys.argv[1:] or ("tri", "mm:general", "mm", "av")]
