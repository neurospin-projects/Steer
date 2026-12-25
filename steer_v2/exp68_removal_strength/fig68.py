"""Exp68 figures from tables/exp68.json.   python3 fig68.py"""
import json
import os
import sys

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import choose68 as K

B, H = K.B, K.H; J = json.load(open(os.path.join(H, "tables", sys.argv[1] if len(sys.argv) > 1 else "exp68.json"))); INK, MUT, GRID, BLUE, ORANGE = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834"; DIV = LinearSegmentedColormap.from_list("d", ["#b3261e", "#e58a84", "#efefef", "#7fa3dc", "#1c5cab"]); SEQ = LinearSegmentedColormap.from_list("s", ["#eef3fb", "#2a78d6", "#12386b"])
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.edgecolor": "#d8d7d1", "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "pdf.fonttype": 42}); XY = np.c_[B.PF[:, 2] + B.PF[:, 0] / 2, B.PF[:, 0] * np.sqrt(3) / 2]; CS = sorted(float(c) for c in J["5-10 %"] if c != "ref"); X = range(len(CS)); BU = (("5-10 %", ORANGE, "5 and 10 % of the labels"), ("100 %", BLUE, "all labels")); key = lambda c: str(c)      # noqa: E702,E731


def save(f, n): [f.savefig(os.path.join(H, "figures", f"{n}.{e}"), dpi=170, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)      # noqa: E702


f, A = plt.subplots(2, 4, figsize=(11, 5.2), layout="constrained"); A = A.ravel(); G = lambda fr, k: np.array([J[fr][key(c)][k] for c in CS])      # noqa: E731
PAN = [("centroid", "Centroid, AP"), ("v1", "Preference chosen per genre, AP"), ("f1", "Macro-F1 at the chosen preference"), ("span", "Reproducible span, AP points"), ("gain", "Per genre minus one common\npreference, AP points"), ("stability", "Rank correlation between seeds"), ("inter", "Genre-specific effect, AP points")]
for a, (k, t) in zip(A, PAN):
    for fr, col, lab in BU:
        v = G(fr, "v1") - G(fr, "common") if k == "gain" else G(fr, k); m = v.mean(1) if v.ndim == 2 else v; a.plot(X, m, color=col, lw=2, marker="o", ms=5, label=lab, zorder=3)
        if v.ndim == 2: [a.scatter(X, v[:, s], color=col, s=9, alpha=.45, linewidths=0, zorder=2) for s in range(3)]      # noqa: E701
        if k in ("centroid", "v1"): p = [r for r in J[fr]["ref"] if r[0].startswith("P ")][0]; a.axhline(float(p[1]), color=col, lw=1, ls=":", zorder=1)      # noqa: E701,E702
    k in ("gain",) and a.axhline(0, color="#c3c2ba", lw=.8); a.set_title(t, fontsize=8.5); a.set_xticks(X, [f"{c:g}" for c in CS]); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
a = A[7]
if "diag" in J and f"rank|{CS[0]}" in J["diag"]:
    for k, ls, l in ((1, "-", "vision"), (2, "--", "text")):
        r = np.array([J["diag"][f"rank|{c}"][str(k)] for c in CS]); a.plot(X, r[:, B.CEN], color=INK, lw=2, ls=ls, marker="o", ms=4, label=f"{l}, centroid"); a.fill_between(X, r.min(1), r.max(1), color="#c3c2ba" if k == 1 else "#96958c", alpha=.35, lw=0)
    a.legend(frameon=False, fontsize=7); a.set_title("Effective rank of the encoder output\n(band: 16 preferences)", fontsize=8.5); a.set_xticks(X, [f"{c:g}" for c in CS]); a.grid(axis="y", color=GRID, lw=.7)
[a.set_xlabel("removal strength (0 = A1, 1 = 54E)") for a in A[4:]]; h, l = A[0].get_legend_handles_labels(); h.append(plt.Line2D([], [], color=MUT, lw=1, ls=":")); l.append("P (plain, no steering)"); f.legend(h, l, loc="outside lower right", ncol=3, frameon=False, fontsize=8); save(f, "fig1_strength")

# landscapes: common effect and rank per strength
f, A = plt.subplots(3, len(CS), figsize=(2.1 * len(CS) + 1, 6.2), layout="constrained")
for j, c in enumerate(CS):
    T = B.load(K.M[c], "5-10 %", "test_ap")[:, :, B.EL["5-10 %"]].mean((0, 2)); Z = [(T - B.load("A1", "5-10 %", "test_ap")[:, B.CEN][:, B.EL["5-10 %"]].mean(), DIV, -5, 5, "AP against the centroid\nof A1, 5-10 % labels")] + [(np.array(J["diag"][f"rank|{c}"][str(k)]), SEQ, 0, 500, f"effective rank, {n}") for k, n in ((1, "vision"), (2, "text")) if "diag" in J and f"rank|{c}" in J["diag"]]
    for i, (z, cm, lo, hi, lab) in enumerate(Z):
        a = A[i, j]; h = a.scatter(XY[:, 0], XY[:, 1], c=z, s=90, cmap=cm, vmin=lo, vmax=hi, linewidths=0, zorder=2); a.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#d8d7d1", lw=.8, zorder=0); a.set_aspect("equal"); a.set_xlim(-.16, 1.16); a.set_ylim(-.22, 1.06); [a.text(x, y, t, ha="center", va=v, color=MUT, fontsize=6.5) for x, y, t, v in ((.5, .94, "R", "bottom"), (-.04, -.09, "U1", "top"), (1.04, -.09, "U2", "top"))]; i == 0 and a.set_title(f"strength {c:g}", fontsize=8.5)
        j == len(CS) - 1 and f.colorbar(h, ax=A[i], shrink=.75, label=lab, extend="both")
[a.axis("off") for a in A.ravel()]; save(f, "fig2_landscapes")
