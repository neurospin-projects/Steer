"""Exp89: the training estimator (V, W, B of mech88.py, held-out two-view batches) against the ground-truth components of the same encoder, and its link with accuracy.   python3 estimator89.py -> icml_outputs/exp89/estimator.json"""
import json
import os
import pickle

import numpy as np

import analyse89 as A

PF = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3]; NM = {(1., 0., 0.): "R", (0., 1., 0.): "U1", (0., 0., 1.): "U2"}; name = lambda q: "C" if q == PF[15] else NM.get(q, "g" + "_".join(f"{v:g}" for v in q)); o = {}      # noqa: E731
for m in ("A1", "54E"):
    for i, s in enumerate(A.SEEDS):
        d = pickle.load(open(os.path.join(A.IO, "exp88", "mech", f"tri_{m}_s{s}.pkl"), "rb")); sh = d["shares"]["none"].mean(0)      # (modality, V W B, preference)
        for k in (1, 2):
            V, W, B = sh[k - 1]; r = [A.G[m, s, f"h{k}", name(q)]["anova"] for q in PF]; tot = np.array([x.sum() for x in r]); S = np.array([x[0] for x in r]); q = o.setdefault(f"{m}|h{k}", dict(spearman_BV_shape_share=[], spearman_V_total=[], BV=[], shape_share=[])); q["spearman_BV_shape_share"].append(A.spear(B / V, S / tot)); q["spearman_V_total"].append(A.spear(V, tot)); q["BV"].append((B / V).tolist()); q["shape_share"].append((S / tot).tolist())
        for rep in ("four heads", "h1h2"):
            for j, f in enumerate(A.FAC):
                for fr in (1., .1, .05):
                    y = [A.AC[m, s, A.REPN[rep], name(q), f, fr][2] for q in PF]; c = o.setdefault(f"link|{m}|{rep}|{f}|{fr}", {})
                    for k in (1, 2):
                        V, W, B = sh[k - 1]; c.setdefault(f"B/V encoder {k}", []).append(A.spear(B / V, y)); c.setdefault(f"V encoder {k}", []).append(A.spear(V, y))
o["prefs"] = [name(q) for q in PF]; json.dump(o, open(os.path.join(A.D, "estimator.json"), "w"), indent=1)
for k, v in o.items():
    if k.startswith("link"):
        if "54E" in k and "four" in k: print(k, {a: round(float(np.mean(b)), 2) for a, b in v.items()})      # noqa: E701
    elif k != "prefs": print(k, {a: np.round(v[a], 2).tolist() for a in ("spearman_BV_shape_share", "spearman_V_total")}, "B/V at C, R, U1, U2", np.mean(v["BV"], 0)[[15, 14, 4, 0]].round(3), "shape share", np.mean(v["shape_share"], 0)[[15, 14, 4, 0]].round(3))      # noqa: E701
