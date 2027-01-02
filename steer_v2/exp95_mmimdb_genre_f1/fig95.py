"""Exp95 figures (PDF and PNG) from tables/exp95.json.   python3 fig95.py"""
import os, sys      # noqa: E401

import matplotlib

matplotlib.use("Agg"); import matplotlib.pyplot as plt      # noqa: E402,E702
import numpy as np                                                   # noqa: E402

import tab95 as T                                                    # noqa: E402

INK, MUT, GRID, BLUE, ORANGE, AQUA = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a"; F = os.path.join(T.H, "figures"); SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef4fc", "#9fc4f0", "#2a78d6", "#123f78"]); plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42}); G, CL, R, M, A = T.G, T.CL, T.R, T.M, T.A
save = lambda f, n: (f.savefig(os.path.join(F, n + ".pdf"), bbox_inches="tight"), f.savefig(os.path.join(F, n + ".png"), dpi=170, bbox_inches="tight"), plt.close(f))      # noqa: E731
XY = np.stack([T.PF[:, 2] + .5 * T.PF[:, 0], T.PF[:, 0] * 3 ** .5 / 2], 1)      # U1 left, U2 right, R top


def tri(ax, v, best=None, v1=None, title="", size=52):
    ax.plot([0, 1, .5, 0], [0, 0, 3 ** .5 / 2, 0], color=GRID, lw=1, zorder=0); ax.scatter(*XY.T, c=v, cmap=SEQ, s=size, edgecolors="white", linewidths=.6, zorder=2)
    if best is not None:
        for j, b in enumerate(best): a = (90 + 120 * j) * np.pi / 180; ax.scatter(XY[b, 0] + .05 * np.cos(a), XY[b, 1] + .05 * np.sin(a), marker="o", s=9, color=ORANGE, edgecolors="white", linewidths=.5, zorder=4)      # noqa: E701,E702
    if v1 is not None: ax.scatter(*XY[v1], marker="s", s=size * 1.9, facecolors="none", edgecolors=INK, linewidths=1.1, zorder=3)      # noqa: E701
    ax.set_title(title, fontsize=7.5, pad=2); ax.set_xlim(-.12, 1.12); ax.set_ylim(-.12, 1.0); ax.set_aspect("equal"); ax.axis("off")


# 1 differences
C = T.ALL; o = np.argsort(-A(R["positives_test"])); f, ax = plt.subplots(1, len(C), figsize=(1.28 * len(C) + 1, 5.6), sharey=True)
for a, c in zip(ax, C):
    g_ = T.gap(c); m, ci = A(g_["mean"])[o], A(g_["ci"])[o]; s = A(g_["supported"])[o]; w = A(g_["worse"])[o]; a.axvline(0, color=MUT, lw=.7); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
    for y in range(G): col = BLUE if m[y] > 0 else ORANGE; a.plot(np.clip(ci[y], -12, 12), [y, y], color=col, lw=1.1, alpha=.55); a.scatter(np.clip(m[y], -12, 12), y, s=20, facecolors=col if s[y] or w[y] else "white", edgecolors=col, linewidths=1.1, zorder=3)      # noqa: E701,E702
    a.set_title(T.lab(c).replace(" (", "\n("), fontsize=8); a.set_xlim(-12.5, 12.5); a.set_xticks([-10, 0, 10]); a.tick_params(length=0)
ax[0].set_yticks(range(G), [CL[i] for i in o]); ax[0].invert_yaxis(); f.supxlabel("STEER minus the method, F1 points (released probe, 95 % interval). Filled: supported after Holm correction. Genres from most to fewest films; intervals cut at 12", fontsize=8); f.tight_layout(w_pad=.4); save(f, "fig1_genre_differences")
# 2 landscapes
V = T.land("f1").mean(0); f, ax = plt.subplots(4, 6, figsize=(9.2, 6.4)); ax = ax.ravel()
for g in range(G): tri(ax[g], V[:, g], T.ST["best"][g], T.ST["v1"][g], f"{CL[g]}  {V[:, g].min():.0f}-{V[:, g].max():.0f}")      # noqa: E701
a = ax[23]; tri(a, np.full(16, .0), title=""); [a.text(x, y, t, ha="center", va="center", fontsize=7) for x, y, t in ((.5, .98, "R shared"), (.02, -.11, "U1 poster"), (.98, -.11, "U2 plot"))]; a.scatter([], [], s=12, color=ORANGE, label="best of one seed"); a.scatter([], [], marker="s", s=60, facecolors="none", edgecolors=INK, label="V1 consensus"); f.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(.5, -.03)); f.suptitle("Validation F1 at the 16 preferences, mean of three seeds (released probe). Dark: highest of the genre; range beside its name", fontsize=8.5, y=.99); f.tight_layout(h_pad=.6); save(f, "fig2_simplex_f1")
# 3 F1 against AP
r = A([T.rc(T.mean["f1"][:, g], T.mean["ap"][:, g]) for g in range(G)]); rs, ra = A(T.ST["rho"][:G]), A(R["steer"]["54E|R0|ap"]["rho"][:G]); q = np.argsort(-r); f = plt.figure(figsize=(8.6, 5)); gs = f.add_gridspec(3, 4, width_ratios=[1.9, .25, 1, 1]); a = f.add_subplot(gs[:, 0]); a.axvline(0, color=MUT, lw=.7); a.axvline(.5, color=MUT, lw=.7, ls=":"); a.grid(axis="y", color=GRID, lw=.5)
for v, c, l, mk in ((r, INK, "F1 against AP", "D"), (rs, ORANGE, "between seeds, F1", "o"), (ra, BLUE, "between seeds, AP", "o")): a.scatter(v[q], range(G), s=22, color=c, marker=mk, edgecolors="white", linewidths=.5, label=l, zorder=3)      # noqa: E701
a.set_yticks(range(G), [CL[i] for i in q]); a.invert_yaxis(); a.set_xlabel("rank correlation of the 16 preferences"); a.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.45, -.1), ncol=3, handletextpad=.1, columnspacing=.8); a.tick_params(length=0)
for i, g in enumerate((q[0], q[G // 2], q[-1])):
    for j, k in enumerate(("f1", "ap")): tri(f.add_subplot(gs[i, 2 + j]), T.mean[k][:, g], A(T.land(k))[:, :, g].argmax(1), T.con[k][g], f"{CL[g]}, {dict(f1='F1', ap='AP')[k]}", 42)      # noqa: E701
f.text(.76, .03, "highest, median and lowest agreement", ha="center", fontsize=7.5, color=MUT); save(f, "fig3_f1_against_ap")
# 4 modality
d = A(T.OUT["strength"]["plot"]) - A(T.OUT["strength"]["poster"]); f, ax = plt.subplots(1, 2, figsize=(8.4, 3.7))
for a, y, n, k in ((ax[0], T.U[A(T.con["f1"][:G])], "V1 consensus: weight U2 minus U1", "network inputs | V1, F1"), (ax[1], A([np.polyfit(T.U, T.mean["f1"][:, g], 1)[0] for g in range(G)]), "slope of validation F1 on U2 minus U1", "network inputs | slope, F1")):
    a.axhline(0, color=GRID, lw=1); a.axvline(0, color=GRID, lw=1); a.scatter(d, y, s=24, color=BLUE, edgecolors="white", linewidths=.6, zorder=3); a.set_xlabel("AP of the plot alone minus AP of the poster alone (test films)"); a.set_ylabel(n); rr, p = T.OUT["modality"][k]; a.set_title(f"Spearman {rr:+.2f}, permutation p = {p:.2f}", fontsize=8.5)
for g in range(G): ax[1].annotate(CL[g], (d[g], np.polyfit(T.U, T.mean["f1"][:, g], 1)[0]), fontsize=5.8, color=MUT, xytext=(3, 2), textcoords="offset points")      # noqa: E701
f.tight_layout(); save(f, "fig4_modality_strength")
# 5 performance against reproducibility
y = A([min(T.gap(c)["mean"][g] for c in T.COMP) for g in range(G)]); f, a = plt.subplots(figsize=(5.6, 4)); a.axhline(0, color=MUT, lw=.7); a.axvline(.5, color=MUT, lw=.7, ls=":"); yes = A(T.yes[:G])
for v, c, l in ((yes, BLUE, "steering and preference reproducible"), (~yes, "white", "not reproducible")): a.scatter(rs[v], y[v], s=30, facecolors=c, edgecolors=BLUE, linewidths=1.1, label=l, zorder=3)      # noqa: E701
[a.annotate(CL[g], (rs[g], y[g]), fontsize=6, color=MUT, xytext=(4, 2), textcoords="offset points") for g in range(G)]; a.set_xlabel("rank correlation of preferences between seeds (validation F1)"); a.set_ylabel("STEER minus the best external method, F1"); a.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2); a.grid(color=GRID, lw=.4); a.set_axisbelow(True); f.tight_layout(); save(f, "fig5_performance_reproducibility")
# 6 steps from the released probe to ours
X = ["released", "no final fit\non validation", "C per genre", "standard-\nised", "balanced\n(our probe)"]; f, ax = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True); HUE = dict(zip(T.ALL, ("#2a78d6", "#1baf7a", "#8a63c9", "#eb6834", "#c98500", "#d55181", "#4a3aa7", "#008300", "#6b6a64")))
for a, k, n in zip(ax, ("f1", "f1c", "ap"), ("F1, threshold 1/2", "F1, threshold from validation", "average precision")):
    a.axhline(0, color=MUT, lw=.8); E = []
    for c in T.ALL: y = [T.gap(c, "genre", k, p)["mean"][23] for p, _ in T.PB]; a.plot(range(5), y, color=HUE[c], lw=1.6, marker="o", ms=4, mec="white", mew=.5); E.append((y[-1], c))      # noqa: E701,E702
    a.set_xticks(range(5), X, fontsize=6.5); a.set_title(n, fontsize=8.5); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True); a.set_xlim(-.2, 4.2)
ax[0].set_ylabel("STEER minus the method, mean of 23 genres"); f.tight_layout(); f.legend([plt.Line2D([], [], color=HUE[c], marker="o", ms=4) for c in T.ALL], [T.lab(c) for c in T.ALL], loc="upper center", bbox_to_anchor=(.5, .02), ncol=len(T.ALL), frameon=False, fontsize=8, columnspacing=1.2); save(f, "fig6_probe_steps")
