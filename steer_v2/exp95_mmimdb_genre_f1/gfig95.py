"""Exp95, figures of the detailed analysis of each genre (PDF, PNG).   python3 gfig95.py"""
import json, os      # noqa: E401

import matplotlib

matplotlib.use("Agg"); import matplotlib.pyplot as plt      # noqa: E402,E702
import numpy as np                                                   # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

import genre95 as Q                                                  # noqa: E402

INK, MUT, GRID, BLUE, ORANGE = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834"; SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef4fc", "#9fc4f0", "#2a78d6", "#123f78"]); plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
D = json.load(open(os.path.join(Q.H, "tables", "genre95.json"))); R, PR = Q.R, Q.PR; XY = np.stack([Q.XYZ[:, 2] + .5 * Q.XYZ[:, 0], Q.XYZ[:, 0] * 3 ** .5 / 2], 1); F = os.path.join(Q.H, "figures"); save = lambda f, n: (f.savefig(os.path.join(F, n + ".pdf"), bbox_inches="tight"), f.savefig(os.path.join(F, n + ".png"), dpi=170, bbox_inches="tight"), plt.close(f))      # noqa: E731
P, K = "F1, released probe", "R0|f1"; S = D["study"][P]; by = {v["genre"]: v for v in S}; L = {w: np.array(R["land"][f"54E|{K}"][w])[:, :, :Q.G] for w in ("sel", "test")}


def tri(ax, v, best=(), v1=None, reg=None, title="", ends=True):
    s = ax.scatter(*XY.T, c=v, cmap=SEQ, s=95, edgecolors="white", linewidths=.7, zorder=2); ax.plot([0, 1, .5, 0], [0, 0, 3 ** .5 / 2, 0], color=GRID, lw=1, zorder=0)
    if v1 is not None: ax.scatter(*XY[v1], marker="s", s=205, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=3)      # noqa: E701
    if reg is not None: ax.scatter(*XY[reg], marker="D", s=250, facecolors="none", edgecolors=MUT, linewidths=1.1, zorder=3)      # noqa: E701
    for b in best: ax.scatter(*XY[b], marker="o", s=20, color=ORANGE, edgecolors="white", linewidths=.6, zorder=4)      # noqa: E701
    for t, x, y, h in (("R", .5, 1.0, "center"), ("U1", -.09, -.1, "right"), ("U2", 1.09, -.1, "left")): ax.text(x, y, t, fontsize=6.5, color=MUT, ha=h, va="center")      # noqa: E701
    ax.set_title(title, fontsize=7.5, pad=5); ax.set_xlim(-.2, 1.2); ax.set_ylim(-.17, 1.07); ax.set_aspect("equal"); ax.axis("off"); ends and ax.text(.5, -.3, f"{np.min(v):.1f} to {np.max(v):.1f}", fontsize=6.5, color=MUT, ha="center", va="center"); return s


o = sorted(S, key=lambda v: -v["diff"]); f, ax = plt.subplots(figsize=(6.6, 5.6)); ax.axvline(0, color=MUT, lw=.8); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
for y, v in enumerate(o):
    c = BLUE if v["diff"] > 0 else ORANGE; ok = v["strongest"] in v["sup"] + v["worse"]; ax.plot(v["ci"], [y, y], color=c, lw=1.6, alpha=.6); ax.scatter(v["diff"], y, s=34, facecolors=c if ok else "white", edgecolors=c, linewidths=1.4, zorder=3); ax.scatter(v["diff_seeds"], [y + .27] * len(v["diff_seeds"]), s=5, color=MUT, zorder=2); ax.text(12.3, y, f"{Q.NM[v['strongest']]}", fontsize=7, color=MUT, va="center")
ax.set_yticks(range(len(o)), [v["genre"] + ("*" if v["films"] < 250 else "") for v in o]); ax.invert_yaxis(); ax.set_xlim(-12, 12); ax.tick_params(length=0); ax.text(12.3, -1.1, "strongest external", fontsize=7, color=INK, va="center"); ax.set_xlabel("STEER minus the strongest external method, F1 points, released probe (95 % interval over films)"); save(f, "fig7_difference_to_strongest_external")
top = [v["genre"] for v in o[:5]]; ab = [v["genre"] for v in sorted((v for v in S if v["A"] and v["B"]), key=lambda v: -v["span"])]; hd = [Line2D([], [], marker=m, ls="", markerfacecolor=c, markeredgecolor=e, markersize=s, label=t) for m, c, e, s, t in (("o", ORANGE, "white", 6, "choice of a seed on validation films"), ("s", "none", INK, 9, "V1 consensus"), ("D", "none", MUT, 9, "regional consensus"))]; ix = {g: i for i, g in enumerate(Q.CL)}; n = max(len(top), len(ab)); f, ax = plt.subplots(2, n, figsize=(1.75 * n, 4.3), gridspec_kw=dict(hspace=.5, wspace=.12)); [a.axis("off") for a in ax.flat]
for a, l, h in zip(ax, (top, ab), ("Five best margins over the strongest external method", "Steering and preference both reproducible, by span")):
    for b, g in zip(a, l): v = by[g]; tri(b, L["test"][:, :, ix[g]].mean(0), [PR.index(x) for x in v["best"]], PR.index(v["v1"]), PR.index(v["regional"]), f"{g}\nspan {v['span']:.1f}, corr. {v['rho']:.2f}")      # noqa: E701,E702
    a[0].text(-.2, 1.62, h, fontsize=8.5, color=INK, ha="left")
f.legend(handles=hd, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.03)); save(f, "fig8_simplex_selected_genres")
gs = list(dict.fromkeys(top + ab)); f, ax = plt.subplots(len(gs), 4, figsize=(7.2, 1.72 * len(gs)), gridspec_kw=dict(hspace=.55))
for a, g in zip(ax, gs):
    v = by[g]
    for j in range(3): tri(a[j], L["sel"][j, :, ix[g]], [PR.index(v["best"][j])], PR.index(v["v1"]), PR.index(v["regional"]), f"{g}, seed {42 + j}")      # noqa: E701,E702
    tri(a[3], L["test"][:, :, ix[g]].mean(0), [], PR.index(v["v1"]), PR.index(v["regional"]), f"{g}, test films")
f.legend(handles=hd, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, .07)); save(f, "fig9_simplex_each_seed")
