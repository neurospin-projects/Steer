"""Exp75: encoders, heads, encoders + heads for every model, choices and intervals of Exp69 (criteria69.py) unchanged.   python3 matched75.py [source …]      -> tables/json/<source>.json"""
import functools, json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads"))
import criteria69 as C                                              # noqa: E402
import lib69 as K                                                   # noqa: E402

FM = ("E", "H", "EH"); STEER = ("A1", "54E", "E70", "E71"); OD = os.path.join(H, "tables", "json"); os.makedirs(OD, exist_ok=True); SOURCES = ("mm:general", "mm", "own:mosei", "own:nn", "own:humor", "C:mosei", "C:nn", "C:humor", "F:mosei", "F:nn", "F:humor", "tri", "av")


def files75(s):
    s.q = {}
    for m in s.models + STEER:
        for d in K.S:
            f = os.path.join(K.X, "exp75", "mm", f"{m}@{d}.npz")
            if os.path.exists(f): z = np.load(f); s.q[m, d] = {k: z[k] for k in z.files}      # noqa: E701,E702


class MM(C.MM):
    def __init__(s, src): super().__init__("mm"); s.models = ("SimCLR", "shared", "GMC", "factorcl", "comm", "P"); files75(s); s.rows = functools.lru_cache(None)(s._rows); s.one = functools.lru_cache(None)(s._one)


class Released(C.Released):
    def __init__(s, src): super().__init__(src); s.models = ("SimCLR", "shared", "GMC", "factorcl", "comm", "P"); files75(s); s.get = functools.lru_cache(None)(s._get)

    def _get(s, m, d, r):
        if (m, d) not in s.q: return None      # noqa: E701
        z = s.q[m, d]; o = np.flatnonzero(z["released_rep"] == r); o = o[np.argsort(z["released_pref"][o])]; return z["released_valid"][o], z["released_test"][o], z["released_pred"][o]


class AV(C.AV):
    """cells of Exp72 with the joined format of av75.py added"""
    def __init__(s, src):
        super().__init__(src); s.models = ("SimCLR", "CLIP", "GMC", "FactorCL", "CoMM", "P")
        for d in K.S:
            f = os.path.join(K.X, "exp72", "cells", f"GMC@{d}.npz")
            if os.path.exists(f): z = np.load(f); s.q["GMC", d] = dict(rows=json.loads(str(z["rows"])), pred=z["pred"], y=z["y"], g=np.unique(z["group"], return_inverse=True)[1])      # noqa: E701,E702
        for (m, d), v in s.q.items():
            f = os.path.join(K.X, "exp75", "av", f"{s.F.get(m, m)}@{d}.npz")
            if os.path.exists(f): z = np.load(f); v["rows"] = v["rows"] + json.loads(str(z["rows"])); v["pred"] = np.concatenate([v["pred"], z["pred"]])      # noqa: E701,E702


def rep(src, m, f):
    if src == "av": return {"SimCLR": {"E": "enc", "H": "unique"}, "FactorCL": {"E": "enc", "H": "cat"}, "GMC": {"E": "enc", "H": "cat"}, "CLIP": {"E": "enc", "H": "shared"}, "CoMM": {"E": "cat", "H": None, "EH": None}}.get(m, {"E": "enc", "H": "heads"}).get(f, f)      # noqa: E701      SimCLR: its trained heads only; CoMM: only its fused output is stored
    if src[:2] == "mm": return f      # noqa: E701
    if src == "tri": return {"E": "enc" if m in STEER + ("P",) else "cat", "H": "heads", "EH": "EH"}.get(f) if m in STEER + ("P",) or f == "E" else None      # noqa: E701
    if m == "CoMM": return {"E": "cat"}.get(f, f)      # noqa: E701
    if m == "shared": return {"E": "enc"}.get(f, f)      # noqa: E701
    if m in ("FactorCL", "GMC"): return {"E": "enc", "H": "cat"}.get(f, f)      # noqa: E701
    if m == "SimCLR": return {"E": "enc"}.get(f, f)      # noqa: E701
    return {"E": "enc", "H": "heads"}.get(f, f)


def run(src):
    S = Released(src) if src == "mm:general" else MM(src) if src == "mm" else AV(src) if src == "av" else C.Real(src); models = S.models if src[:2] == "mm" else ("SimCLR", "CLIP" if src in ("tri", "av") else "shared", "GMC", "FactorCL", "CoMM", "P"); out = dict(source=src, title="MM-IMDb, released multilabel probe" if src == "mm:general" else K.title(src), tasks=list(S.tasks), budgets={}); em = src.endswith(":mosei")
    if em: out["tasks"].append("mean of the six emotions")      # noqa: E701
    ext = (lambda v: np.concatenate([v, v[..., 1:7].mean(-1, keepdims=True)], -1)) if em else (lambda v: v)      # noqa: E731
    for b in S.bud:
        R = {}; bt = {}
        for m in models + STEER:
            for f in FM:
                r = rep(src, m, f); q = None if r is None else S.L(m, r, b)
                if q is None or (m in STEER and len(q[0]) < 3): continue      # noqa: E701      the choice uses two seeds and is scored on the third
                V, T = q; nm = C.NAME.get(m, m)
                for h in (("centroid", "selected") if m in STEER else ("",)):
                    P = C.picks(V, "v1") if h == "selected" else np.full((len(V), V.shape[2]), K.CEN if V.shape[1] > 1 else 0); PB = P if V.shape[1] > 1 else np.full(P.shape, K.CEN); k = f"{nm} {h}".strip(); R.setdefault(k, {})[f] = dict(seeds=ext(C.at(T, P)).tolist(), selection=ext(C.at(V, P)).tolist(), v1=K.v1(V).tolist() if h == "selected" else None); bt[k, f] = ext(S.boot(m, r, b, PB))
        for k in R:                                                  # format chosen by the selection score, mean of the seeds, one per task
            n = len(R[k]["E"]["seeds"][0]) if "E" in R[k] else 0; fs = [f for f in FM if f in R[k]]; c = np.array([np.mean(R[k][f]["selection"], 0) for f in fs]).argmax(0); R[k]["best"] = dict(format=[fs[i] for i in c], seeds=[[R[k][fs[c[t]]]["seeds"][j][t] for t in range(n)] for j in range(len(R[k][fs[0]]["seeds"]))]); bt[k, "best"] = np.stack([bt[k, fs[c[t]]][:, t] for t in range(n)], 1)
        D = {}
        for x in [f"{m} {h}" for m in STEER for h in ("centroid", "selected")]:
            for y in R:
                if y.split()[0] == x.split()[0]: continue      # noqa: E701
                for f in FM + ("best",):
                    if x in R and f in R[x] and f in R[y]:
                        d = np.array(R[x][f]["seeds"]) - np.array(R[y][f]["seeds"]); i = np.array(C.iv(bt[x, f], bt[y, f])); D[f"{x} | {y} | {f}"] = dict(mean=d.mean(0).tolist(), seeds=d.T.tolist(), interval=i.tolist(), word=["better" if i[t, 0] > 0 and d[:, t].min() > 0 else "worse" if i[t, 1] < 0 and d[:, t].max() < 0 else "level" for t in range(d.shape[1])])
        out["budgets"][b] = dict(scores=R, differences=D)
    json.dump(out, open(os.path.join(OD, src.replace(":", "_") + ".json"), "w"), indent=1); print("DONE", src, {b: {k: list(v) for k, v in q["scores"].items()} for b, q in out["budgets"].items()} if len(sys.argv) > 1 else "", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or SOURCES: run(s)      # noqa: E701
