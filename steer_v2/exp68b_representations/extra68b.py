"""EXP68B, post hoc: alignment with the poster - plot requirement, picks, and heads of every strength against the encoders of A1.   python3 extra68b.py -> tables/exp68b_extra.md"""
import collections
import os

import numpy as np

import analyze68b as A

B, K = A.B, A.K; rng = np.random.default_rng(0); L = ["# EXP68B, post hoc (exploratory)", ""]; rk = lambda v: (lambda r: (r - r.mean()) / r.std())(np.argsort(np.argsort(v)).astype(float)); sl = np.linalg.pinv(np.c_[np.ones(16), B.PF[:, 1], B.PF[:, 2]])      # noqa: E731
C = {(c, r, fr): A.cell((c, r, fr))[1] for c in A.CS for r in ("enc", "heads", "shared", "unique", "u1", "u2") for fr in ("5-10 %", "100 %")}
for fr in ("5-10 %", "100 %"):
    adv = B.ADV[B.EL[fr]]; y = rk(adv); P = np.array([rng.permutation(len(y)) for _ in range(5000)]); L += [f"## {fr} of the labels", "", "Rank correlation over genres between the poster - plot advantage and the test AP gained from U2 to R (slope over the 16 points); most frequent V1 consensus picks.", "", "| Representation | Strength | Rank correlation (42, 43, 44) | p | V1 picks (genres) |", "|---|---|---|---|---|"]
    for r in ("enc", "heads", "unique", "u1", "u2"):
        for c in A.CS:
            T = A.load(K.M[c], fr, "test_ap", r); b = -np.einsum("kp,spg->skg", sl, T)[:, 2]; z = np.array([rk(v) for v in b]); o = (z * y).mean(1); n = np.array([(z[:, :] * y[p]).mean(1).mean() for p in P]); L.append(f"| {A.NAME[r]} | {c:g} | {B.sg(o)} | {(1 + (abs(n) >= abs(o.mean())).sum()) / 5001:.3f} | " + ", ".join(f"{B.nm(j)} ({k})" for j, k in collections.Counter(C[c, r, fr]["v1_pick"].tolist()).most_common(4)) + " |")
    L += ["", "| Four heads at strength | Selected AP against the joined encoders of A1 | Centroid against A1, four heads | Selected AUROC against A1, four heads | Macro-F1 against A1, four heads | Span against A1, four heads |", "|" + "---|" * 6]
    for c in A.CS: q, a, e = C[c, "heads", fr], C[0.0, "heads", fr], C[0.0, "enc", fr]; L.append(f"| {c:g} | {', '.join(A.paired(q['v1_genre'] - e['v1_genre']))} | {', '.join(A.paired(q['centroid_genre'] - a['centroid_genre']))} | {B.sg(q['auc'] - a['auc'])} | {B.sg(q['f1'] - a['f1'])} | {', '.join(A.paired(q['span_genre'] - a['span_genre']))} |")      # noqa: E701,E702
    L.append("")
    for r in ("unique", "u1", "u2"): d = {v: A.load("54E", fr, "test_ap", r)[:, j] - A.load("A1", fr, "test_ap", r)[:, j] for v, j in (("R", B.R), ("U1", B.U1), ("U2", B.U2), ("centroid", B.CEN))}; L.append(f"- {A.NAME[r]}, 54E minus A1 at the same preference: " + "; ".join(f"{v} {A.paired(x)[0]}" for v, x in d.items()))      # noqa: E701,E702
    L.append("")
print("\n".join(L)); open(os.path.join(A.H, "tables", "exp68b_extra.md"), "w").write("\n".join(L) + "\n")
import json                                                         # noqa: E402

Q = json.load(open(os.path.join(A.H, "tables", "exp68b.json"))); X = lambda c, r, fr: Q["cells"][f"{c}|{r}|{fr}"]; o = ["## Where the span comes from: best / worst of the 16 preferences per genre, minus A1 (test, optimistic)", "", "| Representation | Budget | 0.1 | 0.25 | 0.5 | 1 |", "|---|---|---|---|---|---|"]      # noqa: E731
for r in ("enc", "heads", "shared", "unique"):
    for fr in ("5-10 %", "100 %"): o.append(f"| {A.NAME[r]} | {fr} | " + " | ".join(f"{np.mean(X(c, r, fr)['best_grid']) - np.mean(X(0.0, r, fr)['best_grid']):+.2f} / {np.mean(X(c, r, fr)['worst_grid']) - np.mean(X(0.0, r, fr)['worst_grid']):+.2f}" for c in A.CS[1:]) + " |")      # noqa: E701
o += ["", "## Strength rule on selection scores (mean of 5, 10, 100 %): centroid / selected AP, stability, genre-specific effect", "", "| Representation | " + " | ".join(f"{c:g}" for c in A.CS) + " |", "|" + "---|" * 6]
for r in ("enc", "heads", "heads_global", "shared", "unique"): t = {c: {k: np.mean([np.mean(X(c, r, fr)["sel"][k]) for fr in K.FR]) for k in ("centroid", "v1", "stability", "inter")} for c in A.CS}; o.append(f"| {A.NAME[r]} | " + " | ".join(f"{q['centroid']:.2f} / {q['v1']:.2f}, {q['stability']:.2f}, {q['inter']:.2f}" for q in t.values()) + " |")      # noqa: E701,E702
print("\n".join(o)); open(os.path.join(A.H, "tables", "exp68b_extra.md"), "a").write("\n".join([""] + o) + "\n")
