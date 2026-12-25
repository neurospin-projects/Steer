"""Exp74 figure: own gain (held-out and training pairs) and damage to the other objectives at each vertex.   python3 fig74.py"""
import json
import os

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(os.path.join(H, "tables", "exp74.json"))); INK, MUT, GRID, BLUE, ORANGE, AQUA = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": "#c9c8c1", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
SR = [s for s in ("tri", "mm", "own_mosei_multitask", "C_mosei_multitask", "own_humor", "C_humor", "av") if f"{s} 54E" in J]; OB = ("R", "U1", "U2"); f, A = plt.subplots(2, len(SR), figsize=(2.15 * len(SR), 4.9), layout="constrained", sharey="row", squeeze=False)
for c, s in enumerate(SR):
    for m, off, al in (("54E", -.17, 1), ("A1", .17, .45)):
        r = J[f"{s} {m}"]
        for i, o in enumerate(OB):
            for row, (k, col) in enumerate((("own test", BLUE), ("other test", ORANGE))):
                v = r[f"{k} {o}"]; A[row, c].bar(i + off, np.mean(v), .3, color=col, alpha=al, lw=0); A[row, c].scatter([i + off] * 3, v, s=9, color=INK, zorder=3, lw=0)
            A[0, c].plot([i + off - .14, i + off + .14], [np.mean(r[f"own train {o}"])] * 2, color=AQUA, lw=2.2, zorder=4)
    A[0, c].set_title(J[f"{s} 54E"]["name"].replace(", ", ",\n"), fontsize=9)
    for a in A[:, c]: a.axhline(0, color=INK, lw=.8); a.set_xticks(range(3), OB); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)      # noqa: E701,E702
A[0, 0].set_ylabel("gain on the vertex's\nown objective, nats"); A[1, 0].set_ylabel("damage to the two other\nobjectives, nats"); A[1, 0].set_yscale("symlog", linthresh=.1); A[1, 0].set_ylim(-.3, 6)
from matplotlib.lines import Line2D; from matplotlib.patches import Patch      # noqa: E402,E702
f.legend(handles=[Patch(color=BLUE, label="54E, own gain, held-out pairs"), Patch(color=BLUE, alpha=.45, label="A1 (no penalty)"), Line2D([], [], color=AQUA, lw=2.2, label="own gain on training pairs"), Patch(color=ORANGE, label="54E, damage"), Patch(color=ORANGE, alpha=.45, label="A1, damage"), Line2D([], [], marker="o", ms=4, ls="", color=INK, label="seeds")], loc="outside lower center", ncol=6, frameon=False, fontsize=8)
f.suptitle("Going from the centroid to a vertex: what the three contrastive losses do (lower row: logarithmic above 0.1)", fontsize=10); [f.savefig(os.path.join(H, "figures", f"EXP74_own_gain_and_damage.{e}"), dpi=180, bbox_inches="tight") for e in ("png", "pdf")]
