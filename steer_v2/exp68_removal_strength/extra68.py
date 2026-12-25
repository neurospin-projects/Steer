"""Exp68, post hoc: does the span come from better or from worse preferences? python3 extra68.py -> tables/extra.md"""
import json
import os

import numpy as np

import choose68 as K

B = K.B; L = ["# Exp68, post hoc checks (test AP; exploratory)", ""]
for fr in ("5-10 %", "100 %"):
    el = B.EL[fr]; g = np.arange(len(el)); A0 = B.load("A1", fr, "test_ap")[:, :, el]; r0 = K.measures(B.load("A1", fr)[:, :, el], A0)["v1_genre"]; L += [f"## {fr} of the labels ({len(el)} genres)", "", "| Strength | Best point of the grid, mean AP minus A1's best (test, optimistic) | Worst point minus A1's worst | Preferences above the same preference of A1 | Genres whose chosen preference beats A1's in 3 seeds | Worse in 3 seeds | AUROC at the chosen preference, minus A1 |", "|" + "---|" * 7]
    au = lambda m: np.array([B.load(m, fr, "test_auc")[a][:, el][B.v1(B.load(m, fr)[:, :, el][K.OTH(a)]), g].mean() for a in range(3)]); a0 = au("A1")      # noqa: E731
    for c, m in K.M.items(): T = B.load(m, fr, "test_ap")[:, :, el]; d = K.measures(B.load(m, fr)[:, :, el], T)["v1_genre"] - r0; M, M0 = T.mean(0), A0.mean(0); L.append(f"| {c:g} | {(M.max(0) - M0.max(0)).mean():+.2f} | {(M.min(0) - M0.min(0)).mean():+.2f} | {(M.mean(1) > M0.mean(1)).sum()} of 16 | {(d > 0).all(0).sum()} | {(d < 0).all(0).sum()} | {B.sg(au(m) - a0)} |")      # noqa: E701,E702
    L.append("")
L += ["## Released probe (weighted-F1 / macro-F1), encoders joined, centroid", ""]
for c, m in K.M.items():
    r = [json.load(open(os.path.join(B.X, "exp68" if "_m" in m else "exp67", "eval", "A", f"{m}@{s}.json"))) for s in B.S]
    if c == 0: print(json.dumps(r[0])[:600])      # noqa: E701
    k = "enc|15"; q = [x.get(k) or x.get("res", {}).get(k) for x in r]; L.append(f"- {c:g}: {q}" if not isinstance(q[0], dict) else f"- strength {c:g}: " + ", ".join(f"{n} {100 ** (abs(np.mean([z[n] for z in q])) <= 1) * np.mean([z[n] for z in q]):.2f}" for n in q[0] if isinstance(q[0][n], float)))
print("\n".join(L)); open(os.path.join(K.H, "tables", "extra.md"), "w").write("\n".join(L) + "\n")
