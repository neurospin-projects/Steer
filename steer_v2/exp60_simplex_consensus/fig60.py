"""Exp60 figures from tables/simplex_<dataset>.json (static PNG and PDF).   python3 fig60.py"""
import json, os      # noqa: E401
import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = {d: json.load(open(os.path.join(H, "tables", f"simplex_{d}.json"))) for d in ("humor", "mosei_multitask")}; INK, MUT = "#1f1f1e", "#6b6a64"; plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False}); SEQ = "Blues"; COL = ["#2a78d6", "#eb6834", "#1baf7a"]
xy = lambda p: (p[2] + p[0] / 2, p[0] * np.sqrt(3) / 2)      # noqa: E731
def tri(ax, P, v, lim, star=None, t=""):
    X = np.array([xy(p) for p in P]); ax.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#d8d7d1", lw=.8, zorder=0); h = ax.scatter(X[:, 0], X[:, 1], c=v, cmap=SEQ, vmin=lim[0], vmax=lim[1], s=85, edgecolors="#8a8983", linewidths=.4)
    if star is not None: ax.scatter(*xy(star), marker="*", s=70, c="#eb6834", edgecolors="white", linewidths=.5, zorder=3)      # noqa: E701
    [ax.text(x, y, s, ha="center", va=va, color=MUT, fontsize=7) for x, y, s, va in ((.5, .97, "R", "bottom"), (-.04, -.09, "U1", "top"), (1.04, -.09, "U2", "top"))]; ax.set_title(t, fontsize=8, pad=9); ax.set_xlim(-.15, 1.15); ax.set_ylim(-.2, 1.08); ax.set_aspect("equal"); ax.axis("off"); return h
def save(f, n): f.savefig(os.path.join(H, "figures", n + ".pdf"), bbox_inches="tight"); f.savefig(os.path.join(H, "figures", n + ".png"), dpi=170, bbox_inches="tight"); plt.close(f)
T = [(d, i) for d in D for i in range(len(D[d]["54E"]["tasks"]))]; nm = lambda d, i: "UR-FUNNY humor" if d == "humor" else "MOSEI " + D[d]["54E"]["tasks"][i]      # noqa: E731
# 1. test, each point minus the centroid, same colour scale everywhere
f, A = plt.subplots(2, 4, figsize=(9, 5))
for ax, (d, i) in zip(A.flat, T):
    q = D[d]["54E"]; v = np.mean(q["test"][i], 0); c = [k for k, p in enumerate(q["prefs"]) if max(p) < .34][0]; h = tri(ax, q["prefs"], v - v[c], (-4, 1), q["consensus"][i], f"{nm(d, i)} [{q['rep'][i]}]\ncentroid {v[c]:.1f}")
f.colorbar(h, ax=A, shrink=.6, label="test balanced accuracy minus the centroid (points)"); f.suptitle("54E over the simplex, 100 % labels, mean of 3 seeds. Star = V1 consensus chosen on validation", x=.44, fontsize=9); save(f, "fig1_simplex_test_54E")
# 2. validation of each seed and consensus
f, A = plt.subplots(3, 8, figsize=(15, 6))
for c, (d, i) in enumerate(T):
    q = D[d]["54E"]
    for s in range(3):
        v = np.array(q["val"][i][s]); h = tri(A[s, c], q["prefs"], v - v.max(), (-4, 0), q["consensus"][i], (nm(d, i) + "\n" if s == 0 else "") + f"seed {42 + s}"); A[s, c].scatter(*xy(q["prefs"][int(v.argmax())]), s=130, facecolors="none", edgecolors="#eb6834", linewidths=1.4, zorder=4)
f.colorbar(h, ax=A, shrink=.5, label="validation minus the seed's best (points)"); f.suptitle("Validation score of each seed, 54E. Ring = best preference of the seed, star = consensus", x=.44, fontsize=9); save(f, "fig2_simplex_validation_per_seed_54E")
# 3. label efficiency
f, A = plt.subplots(1, 2, figsize=(8, 3))
for ax, d in zip(A, D):
    e = D[d]["eff"]
    for k, c, ls in (("P", MUT, "-"), ("SimCLR", COL[2], "-"), ("54E, centroid", COL[0], "--"), ("54E, consensus", COL[0], "-"), ("FactorCL", COL[1], "-")): ax.plot(range(5), e[k], color=c, ls=ls, lw=2, marker="o", ms=4, label=k)      # noqa: E701
    ax.set_xticks(range(5), ["1 %", "5 %", "10 %", "25 %", "100 %"]); ax.set_xlabel("labels"); ax.set_title("UR-FUNNY" if d == "humor" else "MOSEI, mean of 7 tasks", fontsize=9); ax.grid(axis="y", color="#ecebe6", lw=.6)
A[0].set_ylabel("test balanced accuracy"); A[1].legend(frameon=False, fontsize=7); save(f, "fig3_label_efficiency")
# 4. where the span comes from
f, A = plt.subplots(1, 2, figsize=(8, 2.8), sharex=True)
for ax, d in zip(A, D):
    s = D[d]["54E"]["span"]; k = list(s)[::-1]; y = np.arange(len(k)); ax.axvline(0, color=MUT, lw=.8); ax.barh(y + .19, [s[r][2] for r in k], .34, color=COL[0], label="best minus centroid (gain)"); ax.barh(y - .19, [-s[r][3] for r in k], .34, color=COL[1], label="worst minus centroid (loss)"); ax.set_yticks(y, k); ax.set_title("UR-FUNNY" if d == "humor" else "MOSEI", fontsize=9); ax.set_xlabel("points of balanced accuracy, test")
f.legend(*A[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower center", ncols=2, bbox_to_anchor=(.5, -.12)); f.suptitle("Reproducible span of 54E: preference chosen on two seeds, read on the third", fontsize=9, y=1.03); save(f, "fig4_span_gain_or_loss")
