"""Exp85 figures.   python3 fig85.py"""
import json, os      # noqa: E401

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np      # noqa: E402

H = os.path.dirname(os.path.abspath(__file__)); J = lambda n: json.load(open(os.path.join(H, "tables", "json", n + ".json"))); INK, MUT, GRID, BLUE, ORANGE = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834"; M = np.mean      # noqa: E731
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUT, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7})
SRC = ["tri", "mm", "mm_general", "av"] + [f"{p}_{d}" for d in ("mosei", "nn", "humor", "mosi", "sarcasm") for p in ("own", "F", "C")]; SRC = [s for s in SRC if os.path.exists(os.path.join(H, "tables", "json", s + ".json"))]
P = {m: [] for m in ("A1", "54E")}
for s in SRC:
    q = J(s)["budgets"]["all"]
    for m in P:
        a, b = q["models"][m], q["models"][m + "m5"]; P[m] += [(M(a["score"]["v1"], 0)[t], M(b["score"]["v1"], 0)[t], M(a["span"][t]), M(b["span"][t]), a["rho"][t], b["rho"][t]) for t in q["kept"]]
f, ax = plt.subplots(1, 3, figsize=(10.4, 3.6))
for i, (n, lim) in enumerate((("Score at the selected preference", (0, 102)), ("Span between preferences (points)", (-3, 48)), ("Rank correlation between seeds", (-.55, 1.05)))):
    x = ax[i]; x.set_axisbelow(True); x.grid(color=GRID, lw=.7); x.plot(lim, lim, color=MUT, lw=.8, zorder=1); x.set(xlim=lim, ylim=lim, xlabel="15 preferences per update", ylabel="5 preferences per update" if i == 0 else ""); x.set_title(n, loc="left", fontsize=9.5)
    for m, c, k in (("A1", BLUE, "s"), ("54E", ORANGE, "o")): v = np.array(P[m]); x.scatter(v[:, 2 * i], v[:, 2 * i + 1], s=26, color=c, marker=k, edgecolor="white", linewidth=.7, label=m, zorder=3)      # noqa: E701,E702
ax[0].legend(frameon=False, loc="upper left"); f.tight_layout(); f.savefig(os.path.join(H, "figures", "fig1_five_against_fifteen.png"), dpi=200); f.savefig(os.path.join(H, "figures", "fig1_five_against_fifteen.pdf"))
h = J("tri_heads"); PV = ("C", "R", "U1", "U2"); f, ax = plt.subplots(1, 3, figsize=(10.4, 3.3), sharey=True)
for i, n in enumerate(("Shape", "Deformation", "Texture")):
    x = ax[i]; x.set_axisbelow(True); x.grid(axis="y", color=GRID, lw=.7); x.set_title(n, loc="left", fontsize=9.5)
    for m, c, o in (("A1", BLUE, -.12), ("54E", ORANGE, .12)):
        for k, z, dx in ((m, "o", -.045), (m + "m5", "D", .045)):
            v = np.array([np.array(h[k]["heads"]["heldout"][p])[:, i] for p in PV]); a = np.arange(4) + o + dx; x.vlines(a, v.min(1), v.max(1), color=c, lw=1.2); x.plot(a, v.mean(1), z, color=c, mfc=c if k == m else "white", ms=6, mew=1.4, label=f"{m}, {15 if k == m else 5} preferences")
    x.set_xticks(range(4), ["Centroid", "R", "U1", "U2"]); x.set_ylim(0, 104)
ax[0].set_ylabel("Held-out accuracy, four heads (%)"); f.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center"); f.tight_layout(rect=(0, .07, 1, 1)); f.savefig(os.path.join(H, "figures", "fig2_trifeature_by_preference.png"), dpi=200); f.savefig(os.path.join(H, "figures", "fig2_trifeature_by_preference.pdf"))
