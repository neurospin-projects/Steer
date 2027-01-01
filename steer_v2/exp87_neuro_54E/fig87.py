"""Exp87 figure: mean score of five seeds at the 15 preferences, V1 and 54E.   python3 fig87.py <summary.json>[,<summary.json>] <out without extension> [V1,54E,54Epref]"""
import json
import sys

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, MUT = "#1f1f1e", "#6b6a64"; d = {k: v for f in sys.argv[1].split(',') for k, v in json.load(open(f)).items()}; MS = (sys.argv[3] if len(sys.argv) > 3 else 'V1,54E').split(','); NM = {'V1': 'STEER V1', '54E': '54E', '54Epref': '54E, repaired'}; n_ = len(MS); CM = LinearSegmentedColormap.from_list("b", ["#f3f7fc", "#86b6ef", "#2a78d6", "#104281"]); plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "pdf.fonttype": 42})
fig, ax = plt.subplots(n_, 3, figsize=(10.2, .6 + 3.15 * n_)); fig.subplots_adjust(left=.07, right=.99, top=1 - .69 / (.6 + 3.15 * n_), bottom=.69 / (.6 + 3.15 * n_), wspace=.08, hspace=.30)
for c, (t, name) in enumerate((("prematurity", "Prematurity (AUC)"), ("cognition", "Cognition (r)"), ("isomap", "Isomap of folding (r)"))):
    al = [v for m in MS for v in d[f"{m}|{t}"]["curve"].values()]; lo, hi = min(al), max(al)
    for r, m in enumerate(MS):
        q, a = d[f"{m}|{t}"], ax[r, c]
        for k, v in q["curve"].items():
            R, U1, U2 = map(float, k.split("_")); x, y = U2 + R / 2, R * np.sqrt(3) / 2; n = (v - lo) / (hi - lo); s = k == q["consensus"]
            a.scatter(x, y, s=1020, color=CM(n), edgecolor=INK if s else "#ffffff", linewidth=2.4 if s else 1, zorder=3); a.text(x, y, f"{v:.2f}".replace("-0.", "-.").replace("0.", "."), ha="center", va="center", fontsize=9, color="#ffffff" if n > .5 else INK, fontweight="bold" if s else "normal", zorder=4)
        a.text(.5, 1.02, "shared", ha="center", color=MUT); a.text(0, -.17, "unique\nfolding", ha="center", va="top", color=MUT); a.text(1, -.17, "unique\ntractography", ha="center", va="top", color=MUT); a.set_xlim(-.17, 1.17); a.set_ylim(-.16, 1.03); a.set_aspect("equal"); a.axis("off")
        if r == 0: a.set_title(name, fontsize=11, fontweight="bold", pad=16)      # noqa: E701
        if c == 0: a.text(-.24, .45, NM[m], rotation=90, ha="center", va="center", fontsize=11, fontweight="bold")      # noqa: E701
fig.text(.5, .012, "Mean of five training seeds, 5 preferences per update. Black ring: selected preference. Each column has its own colour scale, common to all rows.", ha="center", color=MUT, fontsize=8.5)
for e in ("png", "pdf"): fig.savefig(f"{sys.argv[2]}.{e}", dpi=200)      # noqa: E701
