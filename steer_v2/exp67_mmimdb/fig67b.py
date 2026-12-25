"""EXP67B figures from tables/stability.json and tables/taskdep.json.   python3 fig67b.py"""
import json
import os

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import lib67b as B

H = B.H; ST, TD = (json.load(open(os.path.join(H, "tables", f"{k}.json"))) for k in ("stability", "taskdep")); INK, MUT, GRID, BLUE, ORANGE, AQUA = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a"; SEED = (BLUE, ORANGE, AQUA); MK = ("o", "s", "^"); GC = (BLUE, MUT, ORANGE); DIV = LinearSegmentedColormap.from_list("d", ["#b3261e", "#e58a84", "#efefef", "#7fa3dc", "#1c5cab"]); SEQ = LinearSegmentedColormap.from_list("s", ["#f4f4f1", "#c9c8c2"])
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": "#d8d7d1", "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "pdf.fonttype": 42}); XY = np.c_[B.PF[:, 2] + B.PF[:, 0] / 2, B.PF[:, 0] * np.sqrt(3) / 2]; LOW, FULL = "5-10 %", "100 %"; NAME = {LOW: "5 and 10 % of the labels", FULL: "all labels"}; TG = {LOW: "few_labels", FULL: "all_labels"}


def save(f, n): [f.savefig(os.path.join(H, "figures", f"{n}.{e}"), dpi=170, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)      # noqa: E702


def tri(ax, z=None, vm=None, s=62, cmap=DIV, lo=None):
    ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-.16, 1.16); ax.set_ylim(-.22, 1.06); ax.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#d8d7d1", lw=.8, zorder=0); [ax.text(x, y, t, ha="center", va=v, color=MUT, fontsize=6.5) for x, y, t, v in ((.5, .93, "R", "bottom"), (-.04, -.09, "U1", "top"), (1.04, -.09, "U2", "top"))]
    return None if z is None else ax.scatter(XY[:, 0], XY[:, 1], c=z, s=s, cmap=cmap, vmin=-vm if lo is None else lo, vmax=vm, zorder=2, linewidths=0)


# 8 picks of the three seeds, regions and consensus
for m in ("A1", "54E"):
    for fr in (LOW, FULL):
        q = ST[f"{m}|{fr}"]; adv = B.ADV[B.EL[fr]]; o = np.argsort(-adv); nr = int(np.ceil(len(o) / 6)); f, A = plt.subplots(nr, 6, figsize=(11, 2.0 * nr + .7), layout="constrained"); [a.axis("off") for a in A.ravel()]
        for a, t in zip(A.ravel(), o):
            n = np.array(q["acceptable"][t]).sum(0); h = tri(a, n, 3, s=150, cmap=plt.matplotlib.colors.ListedColormap(["#f7f7f5", "#e3e2dc", "#c3c2ba", "#96958c"]), lo=0); a.scatter(*XY[q["v1"][t]], s=210, facecolors="none", edgecolors=INK, lw=1.3, zorder=5); a.scatter(*XY[q["regional"][t]], s=210, marker="D", facecolors="none", edgecolors=INK, lw=.9, ls=":", zorder=5)
            for s in range(3): a.scatter(XY[q["picks"][t][s], 0] + (-.045, 0, .045)[s], XY[q["picks"][t][s], 1], color=SEED[s], marker=MK[s], s=20, zorder=6, edgecolors="white", linewidths=.5)      # noqa: E701
            a.set_title(f"{q['genres'][t]} ({adv[t]:+.0f})", fontsize=8, pad=2)
        hd = [plt.Line2D([], [], color=SEED[s], marker=MK[s], ls="", ms=5, label=f"best of seed {B.S[s]}") for s in range(3)] + [plt.Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=9, label="V1 consensus"), plt.Line2D([], [], color=INK, marker="D", mfc="none", ls="", ms=8, mew=.7, label="regional consensus")]; f.legend(handles=hd, loc="outside lower center", ncol=5, frameon=False, fontsize=8); cb = f.colorbar(h, ax=A, shrink=.4, ticks=[.375, 1.125, 1.875, 2.625]); cb.ax.set_yticklabels(["0", "1", "2", "3"]); cb.set_label("seeds in which the preference is acceptable"); f.suptitle(f"{m}, {NAME[fr]}: preferences chosen independently by the three seeds (validation only). In brackets: poster minus plot AP", fontsize=9); save(f, f"fig8_picks_{m}_{TG[fr]}")

# 9 observed agreement against chance
f, A = plt.subplots(1, 4, figsize=(11, 2.9), layout="constrained"); K = [("A1", LOW), ("A1", FULL), ("54E", LOW), ("54E", FULL)]; lab = [f"{m}, {'few' if fr == LOW else 'all'} labels" for m, fr in K]
for a, (k, t) in zip(A, (("spearman", "Rank correlation of the 16 preferences"), ("overlap", "Overlap of the acceptable regions"), ("distance", "Distance between picks (lower is better)"))):
    for y, (m, fr) in enumerate(K):
        q = ST[f"{m}|{fr}"]; lo, md, hi = q["null1"][k]; a.plot([lo, hi], [y + .12] * 2, color="#c3c2ba", lw=5, solid_capstyle="butt", zorder=1); a.scatter(q["null2"][k][1], y - .14, marker="|", s=90, color=ORANGE, zorder=2); a.plot([q["null2"][k][0], sorted((q["null2"][k][2], q["null2"][k][1]))[1]], [y - .14] * 2, color=ORANGE, lw=1.2); a.scatter(q["observed"][k], y, color=BLUE, s=42, zorder=3, edgecolors="white", linewidths=.6)
    a.set_title(t, fontsize=8); a.set_yticks(range(4), lab if a is A[0] else [""] * 4); a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True); a.invert_yaxis()
a = A[3]
for y, (m, fr) in enumerate(K): q = ST[f"{m}|{fr}"]; lo, md, hi = q["null3"]["spearman"]; a.plot([lo, hi], [y + .12] * 2, color="#c3c2ba", lw=5, solid_capstyle="butt"); a.scatter(q["residual"]["spearman"], y, color=BLUE, s=42, zorder=3, edgecolors="white", linewidths=.6)      # noqa: E701,E702
a.set_title("Rank correlation after removing the\npreference effect common to all genres", fontsize=8); a.set_yticks(range(4), [""] * 4); a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True); a.invert_yaxis()
f.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", ls="", label="observed"), plt.Line2D([], [], color="#c3c2ba", lw=5, label="random order (95 %; right panel: genres matched at random)"), plt.Line2D([], [], color=ORANGE, lw=1.2, marker="|", ms=9, label="simplex turned or mirrored (range, median)")], loc="outside lower center", ncol=3, frameon=False, fontsize=8); save(f, "fig9_agreement_against_chance")

# 10 raw and double-centred heatmaps, 13 reproducibility between seeds
for fr in (LOW, FULL):
    f, A = plt.subplots(2, 2, figsize=(11, 8.6), layout="constrained"); el = B.EL[fr]; o = np.argsort(-B.ADV[el]); po = np.lexsort((-B.PF[:, 1], -(B.PF[:, 0] - B.PF[:, 2])))
    for i, m in enumerate(("A1", "54E")):
        V = B.load(m, fr)[:, :, el]; D = B.dc(V)[0]; Z = (V - V.mean(1, keepdims=True)).mean(0)
        for j, (z, vm, t) in enumerate(((Z, {"A1": 2, "54E": 6}[m], "genre mean removed"), (D.mean(0), {"A1": 1.5, "54E": 3}[m], "also without the effect common to all genres"))):
            a = A[i, j]; h = a.imshow(z[po][:, o].T, cmap=DIV, vmin=-vm, vmax=vm, aspect="auto"); a.set_xticks(range(16), [B.nm(p) for p in po], rotation=60, ha="right", fontsize=6.5); a.set_yticks(range(len(o)), [f"{B.C[el[t_]]} ({B.ADV[el[t_]]:+.0f})" for t_ in o], fontsize=7); a.set_title(f"{m}: selection AP, {t}", fontsize=8.5); f.colorbar(h, ax=a, shrink=.8, label="points", extend="both"); a.spines[:].set_visible(False); a.tick_params(length=0)
    f.suptitle(f"Genre by preference (R/U1/U2 in %), {NAME[fr]}, mean of 3 seeds. Genres: poster advantage at the top. Preferences: R side left, U2 side right", fontsize=9); save(f, f"fig10_heatmaps_{TG[fr]}")

# 11 landscapes per group, and picks per group
for fr in (LOW, FULL):
    f, A = plt.subplots(2, 4, figsize=(9.6, 5), layout="constrained"); el = B.EL[fr]; g = B.GROUP[el]
    for i, m in enumerate(("A1", "54E")):
        D = B.dc(B.load(m, fr, "test_ap")[:, :, el])[0].mean(0); vm = {"A1": .8, "54E": 1.8}[m]
        for j in range(3): h = tri(A[i, j], D[:, g == j].mean(1), vm, s=95); A[i, j].set_title(f"{m}: {B.GN[j]} ({(g == j).sum()})", fontsize=8, pad=2)      # noqa: E701,E702
        f.colorbar(h, ax=A[i, :3], shrink=.7, label="test AP, effect of the group\n(common effect removed)", extend="both"); a = A[i, 3]; tri(a); P = np.array(TD[f"{m}|{fr}"]["picks"])
        for j in range(3):
            c = np.bincount(P[:, g == j].ravel(), minlength=16) / max(1, 3 * (g == j).sum()); k = c > 0; a.scatter(XY[k, 0] + (-.05, 0, .05)[j], XY[k, 1], s=260 * c[k], color=GC[j], alpha=.85, linewidths=0, zorder=3)
        a.set_title(f"{m}: picks of the seeds", fontsize=8, pad=2)
    f.legend(handles=[plt.Line2D([], [], color=GC[j], marker="o", ls="", label=B.GN[j]) for j in range(3)], loc="outside lower right", ncol=3, frameon=False, fontsize=8, title="Right column, area = share of the group's picks", title_fontsize=7.5); f.suptitle(f"Requirement groups, {NAME[fr]}", fontsize=9); save(f, f"fig11_groups_{TG[fr]}")

# 12 cross-group transfer
f, A = plt.subplots(1, 4, figsize=(11, 2.7), layout="constrained")
for a, (m, fr) in zip(A, K):
    T = np.array(TD[f"{m}|{fr}"]["transfer"]); d = T - T[:, 3:]; h = a.imshow(d, cmap=DIV, vmin=-1.5, vmax=1.5); [a.text(j, i, f"{T[i, j]:+.1f}", ha="center", va="center", color="white" if abs(d[i, j]) > 1 else INK, fontsize=8) for i in range(3) for j in range(4)]; a.set_xticks(range(4), ["poster", "balanced", "plot", "common"], rotation=30, ha="right"); a.set_yticks(range(3), ["poster", "balanced", "plot"] if a is A[0] else [""] * 3); a.set_title(f"{m}, {'few' if fr == LOW else 'all'} labels", fontsize=8.5); a.spines[:].set_visible(False); a.tick_params(length=0)
A[0].set_ylabel("evaluated group"); f.supxlabel("group that chose the preference (left-out genre and seed)", fontsize=8); f.colorbar(h, ax=A, shrink=.8, label="against the common\npreference, points", extend="both"); f.suptitle("Cross-group transfer. Numbers: test AP against the centroid", fontsize=9); save(f, "fig12_transfer")

# 13 requirement against preference
KEY = "slope toward R against U2 (16 points), test films"; f, A = plt.subplots(2, 4, figsize=(11, 5.2), layout="constrained")
for j, (m, fr) in enumerate(K):
    q = TD[f"{m}|{fr}"]; x = np.array(q["adv"]); g = np.array(q["group"]); r = q["relation"]
    for a, y, k, t in ((A[0, j], np.mean([B.PF[np.array(p), 0] - B.PF[np.array(p), 2] for p in q["picks"]], 0), "λ_R − λ_U2", "selected λ_R − λ_U2"), (A[1, j], np.array(r[KEY]["x"]), KEY, "test AP gained from U2 to R")):
        for h in range(3): a.scatter(x[g == h], y[g == h], color=GC[h], s=26, edgecolors="white", linewidths=.5, zorder=3, label=B.GN[h])      # noqa: E701
        a.axhline(0, color="#c3c2ba", lw=.8, zorder=1); a.grid(color=GRID, lw=.6); a.set_axisbelow(True); a.set_title(f"{m}, {'few' if fr == LOW else 'all'} labels: rank corr. {np.mean(r[k]['seeds']):+.2f} (p = {r[k]['p']:.3f})", fontsize=7.5); j == 0 and a.set_ylabel(t + "\n(mean of 3 seeds)")
f.supxlabel("poster minus plot AP of raw CLIP features, validation split", fontsize=8); hd, lb = A[0, 0].get_legend_handles_labels(); f.legend(hd, lb, loc="outside lower right", ncol=3, frameon=False, fontsize=8); save(f, "fig13_requirement_against_preference")

# 14 reproducibility of the genre-specific effect
f, A = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
for a, (m, fr) in zip(A, K):
    el = B.EL[fr]; X, Y = B.dc(B.load(m, fr)[:, :, el])[0], B.dc(B.load(m, fr, "test_ap")[:, :, el])[0]; x = np.concatenate([X[[s for s in range(3) if s != b]].mean(0).ravel() for b in range(3)]); y = np.concatenate([Y[b].ravel() for b in range(3)]); lim = 1.05 * max(np.percentile(abs(x), 99.5), np.percentile(abs(y), 99.5)); a.scatter(x, y, s=5, color=BLUE, alpha=.35, linewidths=0); a.plot([-lim, lim], [-lim, lim], color="#c3c2ba", lw=.8); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal"); a.grid(color=GRID, lw=.6); a.set_axisbelow(True); a.set_title(f"{m}, {'few' if fr == LOW else 'all'} labels: r = {np.corrcoef(x, y)[0, 1]:+.2f}", fontsize=8)
A[0].set_ylabel("test films, left-out seed"); f.supxlabel("selection films, mean of the two other seeds (genre-specific effect, points)", fontsize=8); save(f, "fig14_reproducibility_of_the_genre_specific_effect")
