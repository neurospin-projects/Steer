"""Exp68: choice of one global removal strength from selection scores only (rules of EXP68_PROTOCOL.md). Never opens a test score. python3 choose68.py -> tables/choice.json, tables/choice.md"""
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp67_mmimdb"))
import lib67b as B                                                  # noqa: E402

M = {0.0: "A1", .10: "54E_m010", .25: "54E_m025", .50: "54E_m050", 1.0: "54E"}; FR = ("5 %", "10 %", "100 %"); here = lambda m: all(os.path.exists(os.path.join(B.X, "exp68" if "_m" in m else "exp67", "eval", "B", f"{m}@{s}.npz")) for s in B.S); OTH = lambda a: [s for s in range(3) if s != a]      # noqa: E731,E702
sp = lambda x, y: np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]      # noqa: E731


def measures(V, T=None):
    """V selection scores choose, T is scored (selection scores again here; test scores in analyze68.py). (3 seeds, 16 preferences, genres)"""
    T = V if T is None else T; n = V.shape[2]; g = np.arange(n); v1 = np.zeros((3, n)); com, best, span = np.zeros(3), np.zeros(3), np.zeros((3, n)); hi, lo = V.argmax(1), V.argmin(1)
    for a in range(3):
        o = OTH(a); v1[a] = T[a, B.v1(V[o]), g]; com[a] = T[a, B.groupick(V[o], g)].mean(); best[a] = T[a, V[o].mean((0, 2)).argmax()].mean(); w = V[o].mean(0); span[a] = T[a, w.argmax(0), g] - T[a, w.argmin(0), g]
    D, C = B.dc(T); cr = lambda X: np.mean([(X[a] * X[b]).mean() for a, b in ((0, 1), (0, 2), (1, 2))]); rt = lambda v: float(np.sign(v) * np.sqrt(abs(v)))      # noqa: E731
    return dict(centroid=T[:, B.CEN].mean(1), v1=v1.mean(1), common=com, best_common=best, span=span.mean(1), stability=float(np.mean([sp(V[a, :, t], V[b, :, t]) for t in g for a, b in ((0, 1), (0, 2), (1, 2))])), inter=rt(cr(D)), common_sd=rt(cr(C)), own=np.array([T[a, hi[a], g].mean() for a in range(3)]), v1_genre=v1)


if __name__ == "__main__":
    A = {c: {fr: measures(B.load(m, fr)[:, :, B.EL[fr]]) for fr in FR} for c, m in M.items() if here(m)}; mean = lambda c, f: float(np.mean([f(A[c][fr]) for fr in FR])); T = {}      # noqa: E731
    for c in A:
        T[c] = dict(centroid=mean(c, lambda q: q["centroid"].mean()), selected=mean(c, lambda q: q["v1"].mean()), stability=mean(c, lambda q: q["stability"]), inter=mean(c, lambda q: q["inter"]), span=mean(c, lambda q: q["span"].mean())); T[c]["competitive"] = bool(T[c]["selected"] >= T[0.0]["selected"] - .5 and T[c]["centroid"] >= T[0.0]["centroid"] - 1); T[c]["stable"] = bool(T[c]["stability"] >= .5); T[c]["passes"] = bool(c == 0 or T[c]["competitive"] and T[c]["stable"])
    ok = [c for c in sorted(T) if T[c]["passes"]]; top = max(T[c]["inter"] for c in ok); pick = min(c for c in ok if T[c]["inter"] > top - .05); L = ["# Exp68: choice of the removal strength (selection scores only, mean of the 5, 10 and 100 % budgets)", "", "| Strength | Centroid AP | V1-selected AP | Rank correlation between seeds | Genre-specific effect | Raw span (not used) | Competitive | Stable | Candidate |", "|" + "---|" * 9] + [f"| {c:g} | {q['centroid']:.2f} | {q['selected']:.2f} | {q['stability']:.2f} | {q['inter']:.2f} | {q['span']:.2f} | {'yes' if q['competitive'] else 'no'} | {'yes' if q['stable'] else 'no'} | {'yes' if q['passes'] else 'no'} |" for c, q in sorted(T.items())] + ["", f"Chosen strength: **{pick:g}**" + ("" if len(T) == 5 else " (PARTIAL, not all strengths evaluated)")]
    json.dump(dict(chosen=pick, complete=len(T) == 5, table={str(c): q for c, q in T.items()}), open(os.path.join(H, "tables", "choice.json"), "w"), indent=1); open(os.path.join(H, "tables", "choice.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L[2:]))
