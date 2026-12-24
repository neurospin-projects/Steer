"""Exp55 figures (vector PDF), from the tables of analyze55.py and the probe cells.   python3 figures55.py --root <out> --tables <folder> --fig <folder>"""
import argparse
import os

import matplotlib; matplotlib.use("Agg")                            # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import analyze55 as A

S = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"); INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"; SEQ = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]); COND = A.COND; RN = {"heads": "four heads", "enc": "both encoders"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "pdf.fonttype": 42, "legend.frameon": False, "axes.titlesize": 9, "axes.titlelocation": "left"})
LAM = {"R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1), "C": (1 / 3,) * 3}


def lam(p):
    return LAM.get(p) or tuple(float(x) for x in p[1:].split("_"))


def save(f, d, n):
    f.savefig(os.path.join(d, n + ".pdf"), bbox_inches="tight"); f.savefig(os.path.join(d, n + ".png"), dpi=110, bbox_inches="tight"); plt.close(f)


def ends(ax, items, gap):
    """direct labels at the right end, pushed apart"""
    y = None
    for v, x, t in sorted(items):
        y = v if y is None else max(v, y + gap); ax.text(x, y, " " + t, va="center", ha="left", color=INK, fontsize=7, clip_on=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--tables", required=True); ap.add_argument("--fig", required=True); a = ap.parse_args(); os.makedirs(a.fig, exist_ok=True); B = A.Bench(a.root); T = B.tasks; g = pd.read_csv(os.path.join(a.tables, "all_cells_100pct_linear.csv")); L = pd.read_csv(os.path.join(a.tables, "label_efficiency.csv")); own = {t: B.T[t]["intended"] for t in T}
    # 1, 2 simplex maps
    for k, rep in ((1, "heads"), (2, "enc")):
        f, ax = plt.subplots(len(COND), 3, figsize=(7.2, 8.2), layout="constrained")
        for i, m in enumerate(COND):
            for j, t in enumerate(T):
                q = g[(g.model == m) & (g.rep == rep) & (g.task == t)]; w = np.array([lam(p) for p in q.pref]); x, y = w[:, 1] * 0 + w[:, 2] + w[:, 0] / 2, w[:, 0] * np.sqrt(3) / 2; ce = (q.pref == 'C').values; x, y = np.where(ce, 1.02, x), np.where(ce, .8, y); v = 100 * q.heldout.values; z = ax[i, j]; s = z.scatter(x, y, c=v, cmap=SEQ, vmin=20, vmax=100, s=330, edgecolors="white", linewidths=1.5)
                for xx, yy, vv in zip(x, y, v):
                    z.text(xx, yy, f"{vv:.0f}", ha="center", va="center", fontsize=6.5, color="white" if vv > 55 else INK)
                z.set(xlim=(-.17, 1.17), ylim=(-.2, 1.03), xticks=[], yticks=[], aspect="equal"); z.grid(False); [sp.set_visible(False) for sp in z.spines.values()]; z.text(.5, .99, "R", ha="center", color=INK2); z.text(0, -.19, "U1", ha="center", color=INK2); z.text(1, -.19, "U2", ha="center", color=INK2); z.text(1.02, .95, "centroid", ha="center", color=INK2, fontsize=7); z.set_title(f"{m}: {t}")
        c = f.colorbar(s, ax=ax, shrink=.4, aspect=30); c.set_label("held-out accuracy (%)"); c.outline.set_visible(False); f.suptitle(f"Accuracy over the preference simplex, {RN[rep]} concatenated (100 % of labels)", fontsize=10); save(f, a.fig, f"fig{k}_simplex_{rep}")
    # 3 edges
    for rep in RN:
        f, ax = plt.subplots(2, 4, figsize=(7.4, 3.9), sharey=True, layout="constrained")
        for i, (u, n) in enumerate((("U1", 1), ("U2", 2))):
            for j, m in enumerate(COND):
                it = []
                for t, c in zip(T, S):
                    q = g[(g.model == m) & (g.rep == rep) & (g.task == t)].copy(); w = np.array([lam(p) for p in q.pref]); q["x"] = w[:, n]; q = q[np.isclose(w[:, 0] + w[:, n], 1)].sort_values("x"); ax[i, j].plot(q.x, 100 * q.heldout, color=c, lw=2, marker="o", ms=4, mec="white", mew=.6, label=t); it.append((100 * q.heldout.iloc[-1], 1.0, t))
                ax[i, j].set(title=f"{m}, R to {u}", ylim=(15, 103), xticks=[0, .5, 1], xlabel=f"weight of {u}")
            ax[i, 0].set_ylabel("held-out accuracy (%)")
        h, l_ = ax[0, 0].get_legend_handles_labels(); f.legend(h, l_, loc="outside upper right", ncol=3); f.suptitle(f"Edges of the simplex, {RN[rep]}", x=.01, ha="left", fontsize=10); save(f, a.fig, f"fig3_edges_{rep}")
    # 4 label efficiency
    X = [1, 5, 10, 25, 100]; ser = [("54E, task", "54E, selected point"), ("A1, task", "A1, selected point"), ("P", "plain P"), ("FactorCL", "FactorCL"), ("SimCLR", "SimCLR")]
    f, ax = plt.subplots(2, 4, figsize=(7.6, 4.3), layout="constrained")
    for i, rep in enumerate(RN):
        for j, t in enumerate(T + ["mean"]):
            for (m, n), c in zip(ser, S):
                q = L[(L.rep == rep) & (L.task == t) & (L.method == m)].sort_values("frac"); ax[i, j].plot(X, q.heldout, color=c, lw=2, marker="o", ms=4, mec="white", mew=.6, label=n); ax[i, j].fill_between(X, q.heldout - q.sd.fillna(0), q.heldout + q.sd.fillna(0), color=c, alpha=.13, lw=0)
            ax[i, j].set(xscale="log", xticks=X, xticklabels=X, title=t, ylim=(5, 103)); ax[i, j].minorticks_off()
        ax[i, 0].set_ylabel(f"{RN[rep]}\nheld-out accuracy (%)"); [z.set_xlabel("labels used (%)") for z in ax[1]]
    h, l_ = ax[0, 0].get_legend_handles_labels(); f.legend(h, l_, loc="outside upper center", ncol=5); save(f, a.fig, "fig4_label_efficiency")
    # 4b the control: every method may choose its representation
    f, ax = plt.subplots(1, 4, figsize=(7.6, 2.6), layout="constrained")
    for j, t in enumerate(T + ["mean"]):
        for (m, n), c in zip((("54E", "54E, best representation and point"), ("A1", "A1, best representation and point"), ("P", "P, best representation")), S):
            q = [B.open_choice(m, x / 100) for x in X]; v = np.array([B.acc(o, t)[0] for o in q]); s = np.array([o["sd"][t] or 0 for o in q]); ax[j].plot(X, v, color=c, lw=2, marker="o", ms=4, mec="white", mew=.6, label=n); ax[j].fill_between(X, v - s, v + s, color=c, alpha=.13, lw=0)
        ax[j].set(xscale="log", xticks=X, xticklabels=X, title=t, xlabel="labels used (%)", ylim=(25, 103)); ax[j].minorticks_off()
    ax[0].set_ylabel("held-out accuracy (%)"); h, l_ = ax[0].get_legend_handles_labels(); f.legend(h, l_, loc="outside upper center", ncol=3); save(f, a.fig, "fig4b_label_efficiency_best_representation")
    # 5 suppression against gain
    v = lambda m, p, r, t: B.acc(B.score(m, r, f"only:{p}"), t)[0]      # noqa: E731
    sup = {"shape": lambda m: np.mean([v(m, "C", "h1", "deformation") - v(m, "R", "h1", "deformation"), v(m, "C", "h2", "texture") - v(m, "R", "h2", "texture")]), "deformation": lambda m: v(m, "C", "h1", "shape") - v(m, "U1", "h1", "shape"), "texture": lambda m: v(m, "C", "h2", "shape") - v(m, "U2", "h2", "shape")}; rows = []
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True, layout="constrained")
    for z, fr in zip(ax, (.05, 1.)):
        for t, c, mk in zip(T, S, "osD"):
            q = [(sup[t](m), B.acc(B.score(m, "heads", "intended", fr), t)[0] - B.acc(B.score(m, "heads", "centroid", fr), t)[0], m) for m in COND]; z.scatter(*zip(*[(x, y) for x, y, _ in q]), color=c, marker=mk, s=42, edgecolors="white", label=t, zorder=3); rows += [dict(labels=fr, task=t, model=m, suppression=x, gain=y) for x, y, m in q]
            [z.annotate(m, (x, y), xytext=(5, 4 if m != '54B' or t != 'deformation' else -9), textcoords="offset points", fontsize=6.5, color=INK2) for x, y, m in q if abs(y) > 2 or x > 8]
        z.axhline(0, color=INK2, lw=.7); z.set(title=f"{100 * fr:g} % of labels", xlabel="competing information lost in the single encoder (points)")
    ax[0].set_ylabel("gain at the intended point,\nfour heads (points)"); h, l_ = ax[0].get_legend_handles_labels(); f.legend(h, l_, loc="outside upper center", ncol=3); save(f, a.fig, "fig5_suppression_vs_gain"); pd.DataFrame(rows).to_csv(os.path.join(a.tables, "suppression_vs_gain.csv"), index=False)
    # 6 the four settings
    st = ("centroid", "global", "intended", "task"); f, ax = plt.subplots(2, 4, figsize=(7.4, 4), sharey="col", layout="constrained")
    for i, rep in enumerate(RN):
        for j, t in enumerate(T + ["mean"]):
            for k, (s, c) in enumerate(zip(st, S)):
                ax[i, j].bar(np.arange(4) + (k - 1.5) * .2, [B.acc(B.score(m, rep, s), t)[0] for m in COND], .17, color=c, label={"task": "selected per task", "global": "one global point"}.get(s, s))
            ax[i, j].axhline(B.acc(B.score("P", rep, "centroid"), t)[0], color=INK, lw=1, ls=(0, (3, 2)), label="plain P"); ax[i, j].set(xticks=range(4), xticklabels=COND, title=t, ylim=(0, 105)); ax[i, j].grid(axis="x", visible=False)
        ax[i, 0].set_ylabel(f"{RN[rep]}\nheld-out accuracy (%)")
    h, l_ = ax[0, 0].get_legend_handles_labels(); f.legend(h, l_, loc="outside upper center", ncol=5); save(f, a.fig, "fig6_preference_settings")
    # 7 individual and concatenated representations: accuracy maps
    reps = ["h1", "h2", "r1", "r2", "u1", "u2", "enc", "r1r2", "u1u2", "r1u1", "r2u2", "heads"]; nm = {"enc": "h1 + h2", "r1r2": "r1 + r2", "u1u2": "u1 + u2", "r1u1": "r1 + u1", "r2u2": "r2 + u2", "heads": "all four heads"}; f, ax = plt.subplots(1, 3, figsize=(7.2, 4.2), sharey=True, layout="constrained")
    for z, (m, s, n) in zip(ax, (("P", "centroid", "plain P"), ("A1", "intended", "A1, intended point"), ("54E", "intended", "54E, intended point"))):
        M = np.array([[B.acc(B.score(m, r, s), t)[0] for t in T] for r in reps]); im = z.imshow(M, cmap=SEQ, vmin=5, vmax=100, aspect="auto"); z.set(xticks=range(3), xticklabels=T, yticks=range(12), yticklabels=[nm.get(r, r) for r in reps], title=n); z.grid(False); z.tick_params(length=0); [sp.set_visible(False) for sp in z.spines.values()]; z.set_xticks(np.arange(-.5, 3), minor=True); z.set_yticks(np.arange(-.5, 12), minor=True); z.grid(which="minor", color="white", lw=2); z.tick_params(which="minor", length=0)
        [z.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 50 else INK) for i in range(12) for j in range(3)]
    save(f, a.fig, "fig7_individual_vs_concatenated"); print("figures in", a.fig)


if __name__ == "__main__":
    main()
