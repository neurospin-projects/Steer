"""Exp72, A1 alone (54E on hold): criteria of Exp69 on [h1, h2] (secondary question fixed in advance) and on the four heads.   python3 a1_72.py      -> tables/a1.json"""
import json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import criteria69 as C; import lib69 as K      # noqa: E402,E702
S = C.AV("av"); out = {}; os.makedirs(os.path.join(H, "tables"), exist_ok=True)
for b in S.bud:
    base = {}
    for m in S.models:
        c = {r: S.L(m, r, b) for r in C.BR}; c = {r: q for r, q in c.items() if q is not None and q[0].shape[1] == 1}
        if c: r = max(c, key=lambda r: np.nanmean(c[r][0])); base[C.NAME.get(m, m)] = dict(rep=r, seeds=c[r][1][:, 0, 0], boot=S.boot(m, r, b, np.full((len(c[r][1]), 1), K.CEN))); base[C.NAME.get(m, m)]["all"] = {x: float(q[1].mean()) for x, q in c.items()}      # noqa: E701,E702
    print("##", b, "baselines", {k: (v["rep"], round(float(v["seeds"].mean()), 2), {x: round(y, 1) for x, y in v["all"].items()}) for k, v in base.items()})
    for rep in ("enc", "heads"):
        V, T = S.L("A1", rep, b); P = {h: C.picks(V, h) for h in ("v1", "hi", "lo")}; P["cen"] = np.full(P["v1"].shape, K.CEN); s = {h: C.at(T, p)[:, 0] for h, p in P.items()}; B = {h: S.boot("A1", rep, b, p) for h, p in P.items()}; rg, inf = K.reg(V); d = {k: dict(seeds=(s["v1"] - (v["seeds"] if len(v["seeds"]) == 3 else v["seeds"].mean())).tolist(), interval=C.iv(B["v1"], v["boot"])[0]) for k, v in base.items()}
        o = dict(selected=s["v1"].tolist(), centroid=s["cen"].tolist(), picks=[K.nm(p) for p in V.argmax(1)[:, 0]], v1=K.nm(K.v1(V)[0]), regional=K.nm(rg[0]), state=inf[0]["state"], rho=float(K.rho(V)[0]), span=(s["hi"] - s["lo"]).tolist(), span_interval=C.iv(B["hi"], B["lo"])[0], gain=(s["v1"] - s["cen"]).tolist(), gain_interval=C.iv(B["v1"], B["cen"])[0], against=d, test=T[:, :, 0].tolist()); out[f"{b} {rep}"] = o
        r = lambda v: [round(float(x), 2) for x in v]      # noqa: E731
        print(f"  A1 {rep}: selected {np.mean(o['selected']):.2f} {r(o['selected'])} centroid {np.mean(o['centroid']):.2f} picks {o['picks']} V1 {o['v1']} regional {o['regional']} {o['state']} rho {o['rho']:.2f} span {np.mean(o['span']):.2f} {r(o['span'])} {r(o['span_interval'])} gain {r(o['gain'])} {r(o['gain_interval'])}\n     range over preferences {T.mean(0).min():.2f}-{T.mean(0).max():.2f} at {K.nm(int(T.mean(0)[:, 0].argmin()))}, {K.nm(int(T.mean(0)[:, 0].argmax()))};", {k: (round(float(np.mean(v["seeds"])), 2), r(v["seeds"]), r(v["interval"])) for k, v in d.items()})
json.dump(out, open(os.path.join(H, "tables", "a1.json"), "w"), indent=1)
