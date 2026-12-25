"""Exp76 figures: landscapes with the preferences accepted by V1; heads one by one.   python3 fig76.py"""
import json, os, sys      # noqa: E401

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
INK, MUT, ORANGE, AQUA = "#1f1f1e", "#6b6a64", "#eb6834", "#1baf7a"; CM = LinearSegmentedColormap.from_list("b", ["#eef4fb", "#8fbbea", "#2a78d6", "#123f75"]); plt.rcParams.update({"font.size": 9, "text.color": INK, "pdf.fonttype": 42}); T = ("shape", "deformation", "texture"); VX = (K.R, K.U1, K.U2); XY = np.array([(p[2] + p[0] / 2, p[0] * 3 ** .5 / 2) for p in K.PF]); from matplotlib.tri import Triangulation      # noqa: E402,E702
save = lambda f, n: [f.savefig(os.path.join(H, "figures", f"{n}.{e}"), dpi=170, bbox_inches="tight") for e in ("png", "pdf")]      # noqa: E731


def tri(a, z, lo, hi, t, dec=0):
    hi = max(hi, lo + .5); a.tricontourf(Triangulation(*XY.T), z, levels=np.linspace(lo, hi, 13), cmap=CM, alpha=.4, extend="both"); a.scatter(*XY.T, c=z, cmap=CM, vmin=lo, vmax=hi, s=85, edgecolors="w", lw=1, zorder=3); [a.text(x, y - .06, f"{v:.{dec}f}", ha="center", va="top", fontsize=6.6, zorder=4) for (x, y), v in zip(XY, z)]; a.set_aspect("equal"); a.axis("off"); a.set_xlim(-.14, 1.14); a.set_ylim(-.17, 1.0); a.scatter(*XY[VX[t]], marker="s", s=250, facecolors="none", edgecolors=AQUA, lw=1.8, zorder=5)
    for n, p in zip(("R", "U1", "U2"), VX): x, y = XY[p]; a.text(x + dict(R=0, U1=-.1, U2=.1)[n], y + dict(R=.07, U1=0, U2=0)[n], n, ha="center", va="center" if n != "R" else "bottom", color=MUT, fontsize=8)      # noqa: E701,E702


def consensus(m, b, lab):
    V, Q = K.L("tri", m, "heads", b); f, A = plt.subplots(3, 5, figsize=(13.5, 8.4), layout="constrained"); c = K.v1(V); eps = V.std(0).mean(0)
    for t in range(3):
        lo, hi = V[..., t].min(), V[..., t].max(); ql, qh = Q[..., t].min(), Q[..., t].max()
        for s in range(3):
            a = A[t, s]; v = V[s, :, t]; tri(a, v, lo, hi, t, 1); ok = v.max() - v <= eps[t]; a.scatter(*XY[ok].T, marker="o", s=165, facecolors="none", edgecolors=ORANGE, lw=1.3, zorder=5)
        for k, (q, l_, h_, d) in enumerate(((Q[..., t].mean(0), ql, qh, 1), (K.L("tri", m, "heads", b, "test200")[1][..., t].mean(0), ql, qh, 1))): a = A[t, 3 + k]; tri(a, q, l_, h_, t, d); a.scatter(*XY[c[t]], marker="*", s=230, facecolors=ORANGE, edgecolors="w", lw=.8, zorder=6)      # noqa: E701,E702
        A[t, 0].text(-.3, .43, T[t].capitalize(), rotation=90, va="center", ha="center", fontsize=11, weight="bold"); A[t, 0].text(.98, .93, f"tolerance {eps[t]:.2f}", fontsize=7, color=MUT, ha="center")
    [a.set_title(n, fontsize=9.5) for a, n in zip(A[0], ("Selection, seed 42", "Selection, seed 43", "Selection, seed 44", "3,000 held-out images, mean of seeds", "200 test images, mean of seeds"))]; f.legend(handles=[Line2D([], [], marker="s", ls="", ms=11, mfc="none", mec=AQUA, mew=1.8, label="expected vertex"), Line2D([], [], marker="o", ls="", ms=10, mfc="none", mec=ORANGE, mew=1.3, label="accepted by the seed (within the tolerance)"), Line2D([], [], marker="*", ls="", ms=13, mfc=ORANGE, mec="w", label="V1 consensus")], loc="outside lower center", ncol=3, frameon=False); f.suptitle(f"{m}, four heads, {lab} of the labels: selection scores and held-out accuracy", fontsize=11); save(f, f"EXP76_{m}_consensus_{b.replace(' %', '')}"); plt.close(f)


def heads(b, lab):
    R = ("heads", "enc", "r1", "r2", "u1", "u2"); f, A = plt.subplots(3, 6, figsize=(15.5, 8.2), layout="constrained")
    for i, r in enumerate(R):
        V, Q = K.L("tri", "54E", r, b); c = K.v1(V)
        for t in range(3): q = Q[..., t].mean(0); a = A[t, i]; tri(a, q, q.min(), max(q.max(), q.min() + 1), t); a.scatter(*XY[c[t]], marker="*", s=200, facecolors=ORANGE, edgecolors="w", lw=.8, zorder=6)      # noqa: E701,E702
        A[0, i].set_title(dict(heads="four heads", enc="both encoders").get(r, r), fontsize=10)
    [A[t, 0].text(-.3, .43, T[t].capitalize(), rotation=90, va="center", ha="center", fontsize=11, weight="bold") for t in range(3)]; f.legend(handles=[Line2D([], [], marker="s", ls="", ms=11, mfc="none", mec=AQUA, mew=1.8, label="expected vertex"), Line2D([], [], marker="*", ls="", ms=13, mfc=ORANGE, mec="w", label="V1 consensus on this representation")], loc="outside lower center", ncol=2, frameon=False); f.suptitle(f"54E, {lab} of the labels, held-out accuracy by representation (colour scale of each panel separately)", fontsize=11); save(f, f"EXP76_54E_representations_{b.replace(' %', '')}"); plt.close(f)


for m in ("54E", "A1"):
    for b, l_ in (("5 %", "5 %"), ("10 %", "10 %"), ("25 %", "25 %"), ("all", "100 %")): consensus(m, b, l_)      # noqa: E701
heads("all", "100 %"); heads("5 %", "5 %")
