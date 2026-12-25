"""Exp67, NOT prespecified: every method with the same fixed representation (joined encoders; CoMM: fused + poster-only + plot-only; raw: poster + plot), so that no method pays for choosing its representation on validation.   python3 fixedrep67.py -> tables/fixedrep.md"""
import json
import os

import numpy as np

import probe67 as P

H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs", "exp67"); J = json.load(open(os.path.join(H, "tables", "exp67.json"))); PF = J["prefs"]; S = (42, 43, 44); FR = {"5 %": (.05,), "10 %": (.10,), "5-10 %": (.05, .10), "25 %": (.25,), "100 %": (1.0,)}


def g(m, s, r, fr, el, p=-1):
    q = np.load(os.path.join(X, "eval", "B", f"{m}@{s}.npz" if s else f"{m}.npz")); p = len(q["prefs"]) + p if p < 0 else p; return np.mean([q["test_ap"][(q["row_rep"] == r) & np.isclose(q["row_frac"], f) & (q["row_pref"] == p)].mean(0)[el].mean() for f in FR[fr]])


R = {}; EL = {k: J["res"][f"54E|{k}"]["eligible"] for k in FR}
for fr in FR:
    R["Raw CLIP features", fr] = [g("raw", "", "both", fr, EL[fr])] * 3
    for n, m, r in (("SimCLR", "SimCLR", "enc"), ("FactorCL (extension)", "factorcl", "enc"), ("CoMM, fused", "comm", "fused"), ("CoMM, fused + single modalities", "comm", "all"), ("P (plain, no steering)", "P", "enc"), ("A1, centroid", "A1", "enc"), ("54E, centroid", "54E", "enc")):
        R[n, fr] = [g(m, s, r, fr, EL[fr]) for s in S]
    for m in ("A1", "54E"):
        for k, t in (("v1", "one preference per genre (V1, other seeds)"), ("common", "one common preference (other seeds)")):
            R[f"{m}, {t}", fr] = [float(np.array(J["res"][f"{m}|{fr}"]["strategies"][k])[a][EL[fr]].mean()) for a in range(3)]
names = list(dict.fromkeys(k[0] for k in R)); L = ["# Exp67: same fixed representation for every method (not prespecified)", "", "Mean test AP over the eligible genres, mean ± SD of 3 seeds.", "", "| Method | " + " | ".join(FR) + " |", "|" + "---|" * (len(FR) + 1)] + [f"| {n} | " + " | ".join(f"{np.mean(R[n, f]):.2f} ± {np.std(R[n, f], ddof=1):.2f}" for f in FR) + " |" for n in names]
L += ["", "| Difference (seeds 42, 43, 44) | 5-10 % | 100 % |", "|---|---|---|"]; d = lambda a, b, f: np.subtract(R[a, f], R[b, f]); PL, CM = "P (plain, no steering)", "CoMM, fused + single modalities"      # noqa: E731,E702
for a, b in (("A1, centroid", PL), ("54E, centroid", PL), ("54E, centroid", "A1, centroid"), ("A1, one preference per genre (V1, other seeds)", PL), ("54E, one preference per genre (V1, other seeds)", PL), ("54E, one preference per genre (V1, other seeds)", "54E, one common preference (other seeds)"), ("A1, one preference per genre (V1, other seeds)", CM), ("54E, one preference per genre (V1, other seeds)", CM), ("54E, one preference per genre (V1, other seeds)", "Raw CLIP features"), (PL, "SimCLR"), (PL, "Raw CLIP features")):
    L.append(f"| {a} − {b} | " + " | ".join(f"{d(a, b, f).mean():+.1f} ({', '.join(f'{v:+.1f}' for v in d(a, b, f))})" for f in ("5-10 %", "100 %")) + " |")
open(os.path.join(H, "tables", "fixedrep.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L[4:]))
