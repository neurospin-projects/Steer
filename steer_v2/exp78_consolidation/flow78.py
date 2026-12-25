"""Gradient-flow diagram: 54E, Exp70, Exp71 (one encoder; the other one is the same)."""
import os

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUT, GRID, BLUE, ORANGE = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK})
F, A = plt.subplots(1, 3, figsize=(13.2, 6.1)); F.subplots_adjust(left=.01, right=.99, top=.84, bottom=.13, wspace=.03)


def box(a, x, y, w, h, t, ec=MUT, fc="white", bold=False, sz=9.5):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=.12", fc=fc, ec=ec, lw=1.4, zorder=3)); a.text(x, y, t, ha="center", va="center", zorder=4, weight="bold" if bold else "normal", fontsize=sz)


def arrow(a, p, q, c, rad=0.0): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.1, shrinkA=0, shrinkB=1, mutation_scale=13, connectionstyle=f"arc3,rad={rad}"), zorder=2)


for a, (n, sub, to) in zip(A, (("54E", "removal changes base and adapters", "all"), ("Exp70", "removal changes the adapters only", "adapters"), ("Exp71", "removal changes the heads only", "heads"))):
    a.set_xlim(0, 10); a.set_ylim(-.3, 10.4); a.axis("off"); a.set_title(n, fontsize=15, weight="bold", pad=22); a.text(5, 10.55, sub, ha="center", color=MUT, fontsize=10.5)
    a.add_patch(FancyBboxPatch((.35, 2.35), 9.3, 2.75, boxstyle="round,pad=0,rounding_size=.2", fc="#f7f6f2", ec=GRID, lw=1.5, zorder=0)); a.text(5, 4.72, "encoder i", color=MUT, fontsize=9.5, va="center", ha="center")
    hit = dict(all=("b", "ra", "ua"), adapters=("ra", "ua"), heads=("r", "u"))[to]; fc = lambda k: "#fdeee6" if k in hit else "white"; ec = lambda k: ORANGE if k in hit else MUT      # noqa: E731
    box(a, 1.8, 3.3, 2.3, 1.1, "R adapters\n(weight $\\lambda_R$)", ec("ra"), fc("ra")); box(a, 5, 3.3, 2.75, 1.1, "base\n(all preferences)", ec("b"), fc("b")); box(a, 8.2, 3.3, 2.3, 1.1, "U adapters\n(weight $\\lambda_{Ui}$)", ec("ua"), fc("ua"))
    box(a, 2.6, 6.7, 2.7, .95, "shared head $r_i$", ec("r"), fc("r")); box(a, 7.4, 6.7, 2.7, .95, "unique head $u_i$", ec("u"), fc("u")); box(a, 1.7, 9.2, 2.1, .95, "$L_R$", BLUE, "#eaf2fc", True, 12); box(a, 8.3, 9.2, 2.1, .95, "$L_{Ui}$", BLUE, "#eaf2fc", True, 12)
    arrow(a, (1.95, 8.7), (2.3, 7.2), BLUE); arrow(a, (8.05, 8.7), (7.7, 7.2), BLUE); arrow(a, (2.2, 6.2), (1.8, 3.88), BLUE); arrow(a, (3.1, 6.2), (4.5, 3.88), BLUE); arrow(a, (7.8, 6.2), (8.2, 3.88), BLUE); arrow(a, (6.9, 6.2), (5.5, 3.88), BLUE)
    if to == "heads":
        box(a, 5, 9.2, 3.2, 1.15, "removal penalty\non $r_i$ and $u_i$", ORANGE, "#fdeee6", True); arrow(a, (4.3, 8.6), (3.1, 7.2), ORANGE); arrow(a, (5.7, 8.6), (6.9, 7.2), ORANGE)
    else:
        box(a, 5, .75, 4.4, 1.15, "removal penalty on the\nencoder output $h_i$", ORANGE, "#fdeee6", True); arrow(a, (3.9, 1.35), (2.0, 2.72), ORANGE); arrow(a, (6.1, 1.35), (8.0, 2.72), ORANGE)
        if to == "all": arrow(a, (5, 1.35), (5, 2.72), ORANGE)      # noqa: E701
F.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2.4, label="gradient of the acquisition losses (the same in the three methods)"), plt.Line2D([], [], color=ORANGE, lw=2.4, label="gradient of the removal penalty")], loc="lower center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(.5, .055))
F.text(.5, .03, "Only the adapters receive the preference. The two adapter families are active in proportion to the preference weights.", ha="center", color=MUT, fontsize=9.5)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"); [F.savefig(os.path.join(D, f"EXP78_gradient_flow.{e}"), dpi=180) for e in ("png", "pdf")]
