"""Exp66 figures (static PNG and PDF) from tables/*.json.   python3 fig66.py [own | C | F]      own = Exp58 models, with TriFeature as positive control"""
import json, os, sys      # noqa: E401

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

H = os.path.dirname(os.path.abspath(__file__)); K = sys.argv[1] if len(sys.argv) > 1 else "own"; SRC = (["trifeature", "own_humor", "own_mosei_multitask"] if K == "own" else ["trifeature"] + [f"{K}_{d}" for d in ("humor", "mosi", "sarcasm", "mosei_multitask")]); D = {s: json.load(open(os.path.join(H, "tables", s + ".json"))) for s in SRC if os.path.exists(os.path.join(H, "tables", s + ".json"))}
INK, MUT, GRID, BLUE, ORANGE = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834"; DIV = LinearSegmentedColormap.from_list("d", ["#b3261e", "#e58a84", "#efefef", "#86b3e8", "#1c5cab"]); plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": "#d8d7d1", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
PRE = dict(trifeature="TriFeature", own_humor="UR-FUNNY", own_mosei_multitask="MOSEI", C_humor="UR-FUNNY", F_humor="UR-FUNNY", C_mosi="MOSI", F_mosi="MOSI", C_sarcasm="MUsTARD", F_sarcasm="MUsTARD", C_mosei_multitask="MOSEI", F_mosei_multitask="MOSEI"); TK = [(s, i) for s in D for i in range(len(D[s]["tasks"]))]; nm = lambda s, i: PRE[s] + (" " + D[s]["tasks"][i] if len(D[s]["tasks"]) > 1 else ""); os.makedirs(os.path.join(H, "figures"), exist_ok=True)      # noqa: E731
save = lambda f, n: (f.savefig(os.path.join(H, "figures", f"{n}_{K}.pdf"), bbox_inches="tight"), f.savefig(os.path.join(H, "figures", f"{n}_{K}.png"), dpi=170, bbox_inches="tight"), plt.close(f))      # noqa: E731
FULL, LOW = "100 % of the labels", "5 and 10 % (strict budget)"

# 1. the 16 preferences, test minus centroid
f, A = plt.subplots(int(np.ceil(len(TK) / 4)), 4, figsize=(10.5, 2.35 * np.ceil(len(TK) / 4))); A = A.ravel(); [x.axis("off") for x in A]; VM = 5
for ax, (s, i) in zip(A, TK):
    q = D[s]; c = q["curves|54E"][q["tasks"][i]]; P = np.array(q["prefs"]); z = np.mean(c["test"], 0); ci = int(np.argmin(np.abs(P - 1 / 3).sum(1))); X = np.c_[P[:, 2] + P[:, 0] / 2, P[:, 0] * np.sqrt(3) / 2]; ax.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#d8d7d1", lw=.8, zorder=0); h = ax.scatter(X[:, 0], X[:, 1], c=z - z[ci], cmap=DIV, vmin=-VM, vmax=VM, s=80, edgecolors="#8a8983", linewidths=.4)
    j = int(np.argmin(np.abs(P - np.array(c["consensus"])).sum(1))); ax.scatter(*X[j], s=170, facecolors="none", edgecolors=INK, linewidths=1.2); [ax.text(x, y, t, ha="center", va=v, color=MUT, fontsize=7) for x, y, t, v in ((.5, .96, "R", "bottom"), (-.05, -.08, "U1", "top"), (1.05, -.08, "U2", "top"))]; ax.set_title(f"{nm(s, i)}\ncentroid {z[ci]:.1f}, range {np.ptp(z):.1f}", fontsize=8, pad=8); ax.set_xlim(-.15, 1.15); ax.set_ylim(-.2, 1.1); ax.set_aspect("equal")
f.subplots_adjust(hspace=.5, top=.9); f.colorbar(h, ax=A, shrink=.6, label="points against the centroid (clipped at ±5)", extend="both"); f.suptitle("54E, test score at the 16 preferences, all labels, mean of 3 seeds. Circle = V1 consensus (validation)", fontsize=9, y=1.0); save(f, "fig1_simplex")

# 2. reproducible span, 54E against A1
f, A = plt.subplots(1, 2, figsize=(8.6, .32 * len(TK) + 1.1), sharey=True)
for ax, lab in zip(A, (FULL, LOW)):
    for y, (s, i) in enumerate(TK):
        for m, c, o in (("A1", ORANGE, .16), ("54E", BLUE, -.16)): v = D[s][f"span|{m}|{lab}"][i][3]; ax.plot([min(v), max(v)], [y + o] * 2, color=c, lw=1.2, alpha=.5); ax.scatter(np.mean(v), y + o, color=c, s=30, zorder=3, label=m if y == 0 else None)      # noqa: E701,E702
    ax.axvline(0, color=MUT, lw=.8); ax.set_xscale("symlog", linthresh=5); ax.set_xticks([-5, 0, 2, 5, 10, 20, 40], ["-5", "0", "2", "5", "10", "20", "40"]); ax.set_title(lab, fontsize=8); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("points")
A[0].set_yticks(range(len(TK)), [nm(*t) for t in TK]); A[0].invert_yaxis(); A[1].legend(frameon=False, loc="lower right"); f.suptitle("Reproducible span: best minus worst preference, both chosen on the other seeds. Mean and range of 3 seeds (axis linear up to 5, then logarithmic)", fontsize=9, y=1.02); save(f, "fig2_span")

# 3. transfer between tasks
S = [s for s in D if len(D[s]["tasks"]) > 1]; f, A = plt.subplots(1, len(S), figsize=(3.6 * len(S) + 1, 3.3), squeeze=False, layout="constrained")
for ax, s in zip(A[0], S):
    W = np.mean(D[s]["transfer|54E"], 2); t = D[s]["tasks"]; h = ax.imshow(W, cmap=DIV, vmin=-VM, vmax=VM); [ax.text(q, i, f"{W[i, q]:+.1f}", ha="center", va="center", fontsize=7, color="white" if abs(W[i, q]) > 3.7 else INK, fontweight="bold" if i == q else "normal") for i in range(len(t)) for q in range(len(t))]; ax.set_xticks(range(len(t)), t, rotation=40, ha="right"); ax.set_yticks(range(len(t)), t); ax.set_title(PRE[s], fontsize=8); ax.set_xlabel("evaluated on"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ax.spines]
A[0, 0].set_ylabel("preference chosen for"); f.colorbar(h, ax=A[0].tolist(), shrink=.7, label="points against the centroid", extend="both"); f.suptitle("54E, transfer between tasks, all labels", fontsize=9); save(f, "fig3_transfer")

# 4. gain of the consensus over the centroid and over P
f, A = plt.subplots(1, 2, figsize=(8.6, .32 * len(TK) + 1.1), sharey=True)
for ax, lab in zip(A, (FULL, LOW)):
    for y, (s, i) in enumerate(TK):
        q = D[s][f"54E|{lab}"]; g = np.array(q["G' consensus of the other seeds"][i])
        for n, b, c, o in (("against its centroid", q["A centroid"][i], BLUE, -.16), ("against P, best representation", D[s][f"baselines|{lab}"]["P"][i], ORANGE, .16)): v = g - np.array(b); ax.plot([v.min(), v.max()], [y + o] * 2, color=c, lw=1.2, alpha=.5); ax.scatter(v.mean(), y + o, color=c, s=30, zorder=3, label=n if y == 0 else None)      # noqa: E701,E702
    ax.axvline(0, color=MUT, lw=.8); ax.set_title(lab, fontsize=8); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("points")
A[0].set_yticks(range(len(TK)), [nm(*t) for t in TK]); A[0].invert_yaxis(); A[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(-.1, -.1), ncol=2); f.suptitle("54E at the preference chosen on the two other seeds: mean and range of 3 seeds", fontsize=9, y=1.02); save(f, "fig4_gain")
