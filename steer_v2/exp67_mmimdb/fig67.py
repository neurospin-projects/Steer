"""Exp67 figures (static PNG and PDF) from tables/exp67.json.   python3 fig67.py"""
import json
import os

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(os.path.join(H, "tables", "exp67.json"))); C = J["classes"]; P = np.array(J["prefs"]); INK, MUT, GRID, BLUE, ORANGE, AQUA = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a"; DIV = LinearSegmentedColormap.from_list("d", ["#b3261e", "#e58a84", "#efefef", "#86b3e8", "#1c5cab"]); S = ("42", "43", "44"); LOW, FULL = "5-10 %", "100 %"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": "#d8d7d1", "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "pdf.fonttype": 42}); XY = np.c_[P[:, 2] + P[:, 0] / 2, P[:, 0] * np.sqrt(3) / 2]; idx = lambda p: int(np.abs(P - np.array(p)).sum(1).argmin()); R = lambda m, f: J["res"][f"{m}|{f}"]; rg = {k: np.array(v) for k, v in J["raw_modalities"].items()}; ADV = rg["poster"] - rg["plot"]; BYADV = list(np.argsort(-ADV))      # noqa: E731


def save(f, n):
    [f.savefig(os.path.join(H, "figures", f"{n}.{e}"), dpi=170, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)


def simplex(ax, z, vm, s=62):
    ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-.14, 1.14); ax.set_ylim(-.2, 1.04); ax.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#d8d7d1", lw=.8, zorder=0); [ax.text(x, y, t, ha="center", va=v, color=MUT, fontsize=6.5) for x, y, t, v in ((.5, .92, "R", "bottom"), (-.03, -.08, "U1", "top"), (1.03, -.08, "U2", "top"))]; return ax.scatter(XY[:, 0], XY[:, 1], c=z, cmap=DIV, vmin=-vm, vmax=vm, s=s, edgecolors="white", linewidths=.6, zorder=2)


# 1 simplex per genre, with near-optimal region and the two consensus points
for fr, tag, vm in ((FULL, "all_labels", 4), (LOW, "few_labels", 8)):
    q = R("54E", fr); el = [t for t in BYADV if t in q["eligible"]]; nr = int(np.ceil(len(el) / 6)); f, A = plt.subplots(nr, 6, figsize=(11, 1.95 * nr), layout="constrained"); [a.axis("off") for a in A.ravel()]; T, V = np.array(q["test"]), np.array(q["sel"])
    for a, t in zip(A.ravel(), el):
        z = (T[:, :, t] - T[:, -1:, t]).mean(0); h = simplex(a, z, vm); i = q["info"][C[t]]; r = V[:, :, t].max(1, keepdims=True) - V[:, :, t]; k = (r <= i["tau"]).sum(0) >= 2; a.scatter(XY[k, 0], XY[k, 1], s=8, color=INK, zorder=4, linewidths=0); a.scatter(*XY[idx(i["v1"])], s=125, facecolors="none", edgecolors=INK, lw=1.2, zorder=3); a.scatter(*XY[idx(i["regional"])], s=165, marker="s", facecolors="none", edgecolors=ORANGE, lw=1.2, zorder=3); a.set_title(f"{C[t]} ({ADV[t]:+.0f})", fontsize=8, pad=2)
    f.colorbar(h, ax=A, shrink=.5, label="test AP, points against the centroid", extend="both"); f.suptitle(f"54E, {'all' if fr == FULL else '5 and 10 % of the'} labels, mean of 3 seeds. In brackets: poster minus plot AP of raw CLIP features, largest first\nDot = near-optimal on validation in at least 2 seeds, circle = V1 consensus, square = regional consensus", fontsize=9); save(f, f"fig1_simplex_{tag}")

# 2 validation landscapes per seed
q = R("54E", LOW); V = np.array(q["sel"]); G = [t for t in ("animation", "family", "horror", "documentary", "music", "war") if C.index(t) in q["eligible"]]; f, A = plt.subplots(3, len(G), figsize=(1.75 * len(G) + 1, 5.6), layout="constrained")
for j, g in enumerate(G):
    t = C.index(g)
    for s in range(3):
        z = V[s, :, t]; h = simplex(A[s, j], z - z[-1], 8); k = z.max() - z <= q["info"][g]["tau"]; A[s, j].scatter(XY[k, 0], XY[k, 1], s=8, color=INK, zorder=4, linewidths=0); s == 0 and A[s, j].set_title(g, fontsize=8, pad=2); j == 0 and A[s, j].text(-.3, .4, f"seed {S[s]}", rotation=90, va="center", fontsize=8)
f.colorbar(h, ax=A, shrink=.5, label="selection AP, points against the centroid", extend="both"); f.suptitle("54E, selection scores of each seed, 5 and 10 % of the labels. Dot = near-optimal in this seed", fontsize=9); save(f, "fig2_validation_landscapes")

# 3 complementarity of the raw modalities
f, ax = plt.subplots(figsize=(6.4, 5.4))
for y, t in enumerate(BYADV): ax.plot([min(rg["poster"][t], rg["plot"][t]), rg["both"][t]], [y, y], color="#d8d7d1", lw=1.2, zorder=1)      # noqa: E701
for k, c, l in (("poster", BLUE, "poster"), ("plot", ORANGE, "plot"), ("both", AQUA, "both")): ax.scatter(rg[k][BYADV], range(23), color=c, s=30, zorder=3, label=l, edgecolors="white", linewidths=.6)      # noqa: E701
ax.set_yticks(range(23), [C[t] for t in BYADV]); ax.invert_yaxis(); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("test AP (%), all labels"); ax.legend(frameon=False, loc="lower right"); ax.set_title("Raw CLIP features: genres sorted by the advantage of the poster", fontsize=9, loc="left"); save(f, "fig3_complementarity")

# 4 own preference against one common preference
f, A = plt.subplots(1, 2, figsize=(8.8, 5.2), sharey=True)
for ax, fr in zip(A, (FULL, LOW)):
    q = R("54E", fr); c = np.array(q["strategies"]["centroid"])
    for k, col, o, l in (("v1", BLUE, -.16, "one preference per genre (V1)"), ("common", ORANGE, .16, "one common preference")):
        d = np.array(q["strategies"][k]) - c
        for y, t in enumerate(BYADV):
            if t in q["eligible"]: ax.plot([d[:, t].min(), d[:, t].max()], [y + o] * 2, color=col, lw=1.2, alpha=.5); ax.scatter(d[:, t].mean(), y + o, color=col, s=26, zorder=3, label=l if t == q["eligible"][0] else None)      # noqa: E701,E702
    ax.axvline(0, color=MUT, lw=.8); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("test AP, points against the centroid"); ax.set_title("all labels" if fr == FULL else "5 and 10 % of the labels (19 genres)", fontsize=8)
A[0].set_yticks(range(23), [C[t] for t in BYADV]); A[0].invert_yaxis(); A[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.02, -.09), ncol=2); f.suptitle("54E: a preference per genre is no better than one common preference. Both chosen on the two other seeds, mean and range", fontsize=9, y=.96); save(f, "fig4_specific_vs_common")

# 5 transfer matrix
f, A = plt.subplots(1, 2, figsize=(12.6, 6), layout="constrained")
for ax, m in zip(A, ("A1", "54E")):
    q = R(m, LOW); o = [t for t in BYADV if t in q["eligible"]]; W = np.array(q["transfer"]).mean(2)[np.ix_(o, o)]; h = ax.imshow(W, cmap=DIV, vmin=-8, vmax=8); ax.set_xticks(range(len(o)), [C[t] for t in o], rotation=90); ax.set_yticks(range(len(o)), [C[t] for t in o]); ax.set_title(m, fontsize=9); ax.set_xlabel("evaluated on"); [ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1)) for i in range(len(o))]
A[0].set_ylabel("preference chosen for"); f.colorbar(h, ax=A, shrink=.6, label="test AP, points against the centroid", extend="both"); f.suptitle("Transfer of the preference between genres, 5 and 10 % of the labels, mean of 3 seeds. Task-specific preferences would give a diagonal; columns of one colour mean that any chosen preference helps", fontsize=9); save(f, "fig5_transfer")

# 6 label efficiency: gain over raw features
f, ax = plt.subplots(figsize=(6.6, 3.8)); x = range(4); FR = ("5 %", "10 %", "25 %", "100 %"); base = [np.array(J["raw"][k])[R("54E", k)["eligible"]].mean() for k in FR]; get = lambda n, k: np.array(R(n.split("|")[0], k)["strategies"][n.split("|")[1]] if "|" in n else J["base"][f"{n}|{k}"])[:, R("54E", k)["eligible"]].mean(1); E = []      # noqa: E731
for n, l, c, ls in (("comm", "CoMM", ORANGE, "-"), ("P", "P", MUT, "-"), ("A1|v1", "A1, preference per genre", AQUA, "-"), ("54E|v1", "54E, preference per genre", BLUE, "-"), ("54E|centroid", "54E, centroid", BLUE, "--")):
    v = np.array([get(n, k) - b for k, b in zip(FR, base)]); ax.plot(x, v.mean(1), color=c, ls=ls, lw=2, marker="o", ms=5, label=l); ax.fill_between(x, v.min(1), v.max(1), color=c, alpha=.12, lw=0)
ax.axhline(0, color=MUT, lw=.8); ax.set_xticks(x, FR); ax.set_xlabel("labelled films"); ax.set_ylabel("mean test AP, points against raw CLIP"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5)); ax.set_title("Label efficiency, mean and range of 3 seeds", fontsize=9, loc="left"); save(f, "fig6_label_efficiency")

# 7 stability between seeds
f, ax = plt.subplots(figsize=(6.4, 5.2))
for fr, c, o in ((FULL, BLUE, -.14), (LOW, ORANGE, .14)): q = R("54E", fr); e = [t for t in BYADV if t in q["eligible"]]; ax.scatter([q["info"][C[t]]["spearman"] for t in e], [BYADV.index(t) + o for t in e], color=c, s=30, label="all labels" if fr == FULL else "5 and 10 %", edgecolors="white", linewidths=.6, zorder=3)      # noqa: E701,E702
ax.axvline(.5, color=MUT, lw=.8, ls="--"); ax.axvline(0, color=MUT, lw=.8); ax.set_xlim(-1, 1); ax.set_yticks(range(23), [C[t] for t in BYADV]); ax.invert_yaxis(); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("rank correlation of the 16 preferences between seeds (dashed: criterion 0.5)"); ax.legend(frameon=False, loc="lower left"); ax.set_title("54E: stability of the selection scores", fontsize=9, loc="left"); save(f, "fig7_stability")
print(sorted(os.listdir(os.path.join(H, "figures"))))
