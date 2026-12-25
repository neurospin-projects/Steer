"""Matched representations: one row per method, one marker per format.   python3 fig75.py      -> figures/EXP75_formats_all|few.png, .pdf"""
import json, os      # noqa: E401

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "tables", "json"); INK, MUT, GRID = "#1f1f1e", "#6b6a64", "#ecebe6"; FM = (("E", "encoders", "#2a78d6", "o"), ("H", "trained heads", "#eb6834", "s"), ("EH", "encoders + heads", "#1baf7a", "D")); RN = ("SimCLR", "CLIP-style", "GMC", "FactorCL", "CoMM", "P", "A1 selected", "54E selected", "E70 selected", "E71 selected"); LB = {"CLIP-style": "CLIP", "P": "P (plain)", "A1 selected": "A1", "54E selected": "54E", "E70 selected": "Exp70", "E71 selected": "Exp71"}
PN = (("tri", 1, "TriFeature: deformation"), ("tri", 2, "TriFeature: texture"), ("mm:general", 0, "MM-IMDb: weighted F1"), ("mm", -1, "MM-IMDb: mean AP"), ("av", 0, "AV-MNIST: digit"), ("own:nn", 0, "MOSEI sentiment, own pipeline"), ("C:nn", 0, "MOSEI sentiment, CoMM pipeline"), ("own:humor", 0, "UR-FUNNY, own pipeline")); plt.rcParams.update({"font.size": 9, "text.color": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": "#c9c8c1", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
for b, bn in (("all", "100 % of the labels"), ("few", "5-10 % of the labels")):
    F, A = plt.subplots(2, 4, figsize=(13.5, 6.4), layout="constrained"); [a.axis("off") for a in A.flat]
    for a, (s, t, n) in zip(A.flat, PN):
        f = os.path.join(D, s.replace(":", "_") + ".json")
        if not os.path.exists(f) or b not in (B := json.load(open(f))["budgets"]): continue      # noqa: E701
        a.axis("on"); R = B[b]["scores"]; ms = [m for m in RN if m in R]
        for y, m in enumerate(ms[::-1]):
            v = [(np.array(R[m][k]["seeds"])[:, t], c, mk) for k, _, c, mk in FM if k in R[m]]; q = [z.mean() for z, _, _ in v]; a.plot([min(q), max(q)], [y, y], color="#dcdad2", lw=2.5, zorder=1); [(a.scatter(z, [y] * len(z), s=7, color=c, alpha=.5, lw=0, zorder=2), a.scatter(z.mean(), y, s=46, color=c, marker=mk, edgecolors="white", lw=.9, zorder=3)) for z, c, mk in v]
        a.set_yticks(range(len(ms)), [LB.get(m, m) for m in ms[::-1]]); a.tick_params(length=0); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); a.set_title(n, fontsize=10)
    F.legend(handles=[*[plt.Line2D([], [], marker=mk, color=c, ls="", ms=7, label=l_) for _, l_, c, mk in FM], plt.Line2D([], [], marker="o", color=MUT, ls="", ms=3, label="one seed")], loc="outside lower center", ncol=4, frameon=False); F.suptitle(f"The same representation for every method, {bn} (test score; STEER models: preference chosen on two seeds, scored on the third)", fontsize=10.5); [F.savefig(os.path.join(H, "figures", f"EXP75_formats_{b}.{e}"), dpi=170) for e in ("png", "pdf")]; plt.close(F)
