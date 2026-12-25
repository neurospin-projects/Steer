"""EXP68B figures from tables/exp68b.json.   python3 fig68b.py"""
import json
import os

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import analyze68b as A_

B, H, NAME = A_.B, A_.H, A_.NAME; Q = json.load(open(os.path.join(H, "tables", "exp68b.json"))); X = lambda c, r, fr: Q["cells"][f"{float(c)}|{r}|{fr}"]; INK, MUT, GRID, BLUE, ORANGE, AQUA = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a"; DIV = LinearSegmentedColormap.from_list("d", ["#b3261e", "#e58a84", "#efefef", "#7fa3dc", "#1c5cab"]); CS = A_.CS; FOUR = ("enc", "shared", "unique", "heads"); FC = dict(enc=INK, shared=BLUE, unique=ORANGE, heads=AQUA); BU = {"5-10 %": ("few_labels", "5 and 10 % of the labels"), "100 %": ("all_labels", "all labels")}      # noqa: E731
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.edgecolor": "#d8d7d1", "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "pdf.fonttype": 42}); XY = np.c_[B.PF[:, 2] + B.PF[:, 0] / 2, B.PF[:, 0] * np.sqrt(3) / 2]


def save(f, n): [f.savefig(os.path.join(H, "figures", f"{n}.{e}"), dpi=160, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)      # noqa: E702


def tri(a, z, vm, s=80):
    a.axis("off"); a.set_aspect("equal"); a.set_xlim(-.16, 1.16); a.set_ylim(-.22, 1.06); a.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#d8d7d1", lw=.8, zorder=0); [a.text(x, y, t, ha="center", va=v, color=MUT, fontsize=6.5) for x, y, t, v in ((.5, .94, "R", "bottom"), (-.04, -.09, "U1", "top"), (1.04, -.09, "U2", "top"))]; return a.scatter(XY[:, 0], XY[:, 1], c=z, s=s, cmap=DIV, vmin=-vm, vmax=vm, linewidths=0, zorder=2)


for fr, (tag, lab) in BU.items():
    # 1 test landscapes, four representations by strength, against A1's centroid of the same representation
    f, A = plt.subplots(4, 5, figsize=(10.6, 7.6), layout="constrained"); D = {(r, c): np.array(X(c, r, fr)["landscape"]) - np.array(X(0, r, fr)["landscape"])[B.CEN] for r in FOUR for c in CS}; vm = np.percentile(np.abs(np.concatenate(list(D.values()))), 97)
    for i, r in enumerate(FOUR):
        for j, c in enumerate(CS): h = tri(A[i, j], D[r, c], vm); i == 0 and A[i, j].set_title(f"strength {c:g}", fontsize=8.5); j == 0 and A[i, j].text(-.42, .42, NAME[r], rotation=90, va="center", ha="center", fontsize=8)      # noqa: E701,E702
    f.colorbar(h, ax=A, shrink=.5, label="test AP against the centroid of A1, same representation", extend="both"); f.suptitle(f"Test AP over the simplex, {lab}, mean of genres and seeds. Same color scale everywhere", fontsize=9); save(f, f"fig1_landscapes_{tag}")
    # 2 individual seeds, selection scores, picks and consensus on the mean landscape
    for c in CS:
        f, A = plt.subplots(3, 4, figsize=(8.8, 6.1), layout="constrained"); D = {r: np.array(X(c, r, fr)["landscape_sel"]) for r in FOUR}; D = {r: v - v.mean(1, keepdims=True) for r, v in D.items()}; vm = np.percentile(np.abs(np.concatenate([v.ravel() for v in D.values()])), 97)
        for j, r in enumerate(FOUR):
            v = D[r][:, :, None]; con = int(B.v1(v)[0]); reg = B.ix(A_.RG.regional({s: dict(zip(B.PT, v[s, :, 0])) for s in range(3)}, B.PT, range(3))[0])
            for s in range(3): a = A[s, j]; h = tri(a, D[r][s], vm); a.scatter(*XY[D[r][s].argmax()], marker="x", s=26, color=INK, lw=1.4, zorder=5); a.scatter(*XY[con], s=165, facecolors="none", edgecolors=INK, lw=1.3, zorder=4); a.scatter(*XY[reg], s=190, marker="D", facecolors="none", edgecolors=INK, lw=.9, ls=":", zorder=4); s == 0 and a.set_title(NAME[r], fontsize=8.5); j == 0 and a.text(-.4, .42, f"seed {B.S[s]}", rotation=90, va="center", ha="center", fontsize=8)      # noqa: E701,E702
        f.colorbar(h, ax=A, shrink=.5, label="selection AP, mean of genres, against the mean of the 16", extend="both"); f.legend(handles=[plt.Line2D([], [], color=INK, marker="x", ls="", label="best of the seed"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ms=9, ls="", label="V1 consensus"), plt.Line2D([], [], color=INK, marker="D", mfc="none", ms=8, mew=.7, ls="", label="regional consensus")], loc="outside lower center", ncol=3, frameon=False); f.suptitle(f"Strength {c:g}, {lab}: common landscape of each seed", fontsize=9); save(f, f"fig2_seeds_m{round(100 * c):03d}_{tag}")
PAN = (("centroid", "Centroid AP"), ("v1", "Selected AP"), ("f1", "Macro-F1"), ("span", "Reproducible span"), ("gain", "Per genre minus\ncommon preference"), ("stability", "Rank correlation\nbetween seeds"), ("inter", "Genre-specific\neffect"))


def val(c, r, fr, k): q = X(c, r, fr); return np.array(q["v1"]) - np.array(q["common"]) if k == "gain" else np.atleast_1d(q[k])      # noqa: E702


# 3 strength curves, four concatenations together
f, A = plt.subplots(2, 7, figsize=(14, 4.8), layout="constrained"); x = range(5)
for i, (fr, (_, lab)) in enumerate(BU.items()):
    for j, (k, t) in enumerate(PAN):
        a = A[i, j]; [a.plot(x, [val(c, r, fr, k).mean() for c in CS], color=FC[r], lw=2, marker="o", ms=4, label=NAME[r], ls="--" if r == "enc" else "-") for r in FOUR]; i == 0 and a.set_title(t, fontsize=8.5); a.set_xticks(x, [f"{c:g}" for c in CS]); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); k == "gain" and a.axhline(0, color="#c3c2ba", lw=.8); j == 0 and a.set_ylabel(lab); i == 1 and a.set_xlabel("removal strength")
h, l = A[0, 0].get_legend_handles_labels(); f.legend(h, l, loc="outside lower center", ncol=4, frameon=False); save(f, "fig3_strength_concatenations")
# 4 every representation
f, A = plt.subplots(12, 7, figsize=(12.5, 17), layout="constrained")
for i, r in enumerate(A_.MAIN):
    for j, (k, t) in enumerate(PAN):
        a = A[i, j]
        for fr, col in (("5-10 %", ORANGE), ("100 %", BLUE)):
            v = [val(c, r, fr, k) for c in CS]; a.plot(x, [z.mean() for z in v], color=col, lw=1.8, marker="o", ms=3.5, label=BU[fr][1]); [a.scatter([y] * len(z), z, color=col, s=6, alpha=.45, linewidths=0) for y, z in zip(x, v) if len(z) == 3]; k in ("centroid", "v1") and a.axhline(Q["P"][f"{r}|{fr}"], color=col, lw=.9, ls=":")
        i == 0 and a.set_title(t, fontsize=8.5); j == 0 and a.set_ylabel(NAME[r], color=INK); a.set_xticks(x, [f"{c:g}" for c in CS] if i == 11 else [""] * 5); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); a.tick_params(labelsize=6.5); k == "gain" and a.axhline(0, color="#c3c2ba", lw=.8)
h, l = A[0, 6].get_legend_handles_labels(); h.append(plt.Line2D([], [], color=MUT, lw=.9, ls=":")); l.append("P (plain, no steering), same representation"); f.supxlabel("removal strength (0 = A1, 1 = 54E)", fontsize=8.5); f.legend(h, l, loc="outside upper center", ncol=3, frameon=False); save(f, "fig4_strength_every_representation")
