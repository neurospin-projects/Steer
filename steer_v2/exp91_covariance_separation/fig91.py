"""Exp91: the six figures of the report.   python3 fig91.py  -> figures/exp91_fig<N>_*.pdf|png"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                 # noqa: E402

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import an91 as A                                                   # noqa: E402

INK, MUT, GRID = "#1f1f1e", "#6b6a64", "#ecebe6"; MC = {"P": "#8a63c9", "A1": "#2a78d6", "54E": "#eb6834"}; CO = {"shape": "#2a78d6", "deformation": "#eb6834", "texture": "#1baf7a", "interactions": "#8a63c9", "residual": "#cfcdc4"}; R, O, BEST, S3 = A.R, json.load(open(os.path.join(A.D, "results.json"))), A.BEST, A.SD
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def simplex(ax, val, fmt, cm, lim):
    """R top, U1 left, U2 right"""
    P = [k for k in val]; xy = {}
    for p in P: q = {"C": (1 / 3,) * 3, "R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1)}.get(p) or tuple(float(v) for v in p[1:].split("_")); xy[p] = (q[2] + q[0] / 2, q[0] * .87) if p != "C" else (.95, .80)      # noqa: E701,E702
    x = np.array([xy[p] for p in P]); v = np.array([val[p] for p in P]); s = ax.scatter(*x.T, c=v, cmap=cm, s=330, vmin=lim[0], vmax=lim[1], edgecolors=[INK if p == "C" else "white" for p in P], linewidths=.8)
    for p, (a, b), w in zip(P, x, v): ax.text(a, b, format(w, fmt), ha="center", va="center", fontsize=6.3, color="white" if (w - lim[0]) / (lim[1] - lim[0] + 1e-12) > .55 else INK)      # noqa: E701
    [ax.text(a, b, t, ha="center", va="center", fontsize=7.5, color=MUT) for a, b, t in ((.5, 1.02, "R"), (-.03, -.15, "U1"), (1.03, -.15, "U2"), (.95, .97, "centroid"))]; ax.set_xlim(-.14, 1.14); ax.set_ylim(-.22, 1.08); ax.axis("off"); return s


def save(f, n): [f.savefig(os.path.join(H, "figures", f"exp91_{n}.{e}"), dpi=200, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)      # noqa: E302,E702
def ax_(a, x="", y="", t=""): a.grid(color=GRID, lw=.6); a.set_axisbelow(True); a.set_xlabel(x); a.set_ylabel(y); a.set_title(t)      # noqa: E302,E702


def f1():
    f, X = plt.subplots(2, 4, figsize=(7.4, 4), sharex=True, sharey=True, gridspec_kw=dict(wspace=.1, hspace=.3))
    for i, k in enumerate((1, 2)):
        for j, p in enumerate(("C", "R", "U1", "U2")):
            a = X[i, j]
            for m in ("A1", "54E"):
                for q, ls in (("spec_B", "-"), ("spec_W", (0, (3, 1.5)))): y = np.mean([R[m, s, f"h{k}", p]["truth"][q][:14 if q == "spec_B" else 100] for s in S3], 0).clip(1e-7); a.plot(np.arange(1, len(y) + 1), y, color=MC[m], ls=ls, lw=1.6)      # noqa: E701,E702
            a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1e-6, 2); ax_(a, "component" if i else "", f"encoder {k}\neigenvalue" if j == 0 else "", {"C": "Centroid", "R": "R vertex", "U1": "U1 vertex", "U2": "U2 vertex"}[p])
    h = [plt.Line2D([], [], color=MC[m], lw=1.6, ls=l_) for m in ("A1", "54E") for l_ in ("-", (0, (3, 1.5)))]; f.legend(h, ["A1, shape (B)", "A1, the rest (W)", "54E, shape (B)", "54E, the rest (W)"], loc="lower center", ncol=4, bbox_to_anchor=(.5, -.07)); save(f, "fig1_spectra")


def f2():
    from matplotlib.colors import LinearSegmentedColormap as L; cm = L.from_list("b", ["#eef4fc", "#2a78d6", "#123a6b"]); f, X = plt.subplots(2, 4, figsize=(7.6, 4.1), gridspec_kw=dict(wspace=.12, hspace=.25))
    for i, k in enumerate((1, 2)):
        for j, (m, e) in enumerate((("A1", 0), ("A1", 1), ("54E", 0), ("54E", 1))):
            v = {p: float(np.mean([R[m, s, f"h{k}", p]["truth"]["omega"] if not e else np.nanmean(R[m, s, f"h{k}", p]["est"]["learned", 128][BEST][:, 0]) for s in S3])) for p in A.PF}; a = X[i, j]; simplex(a, v, ".2f", cm, (0, 1)); a.set_title(f"{m}, encoder {k}\n" + ("estimated" if e else "true"), fontsize=8)
    save(f, "fig2_simplex")


def f3():
    f, X = plt.subplots(1, 4, figsize=(7.8, 2.2), gridspec_kw=dict(wspace=.5))
    for j, k in enumerate((1, 2)):
        a = X[j]
        for m in ("A1", "54E"): a.scatter(A.TRU[m, k].ravel(), A.est(m, k, ("learned", 128), BEST).ravel(), s=13, color=MC[m], edgecolor="white", lw=.4, label=m)      # noqa: E701
        a.plot([0, 1], [0, 1], color=MUT, lw=.8); ax_(a, "true overlap", "estimate, 128 images" if j == 0 else "", f"Encoder {k}")
        b = X[2 + j]; n = (64, 128, 256, 512, 1024, 3000)
        for e, c in zip(("graph+", "projection corrected", "projection"), ("#1f1f1e", "#1baf7a", "#8a63c9")): b.plot(n, [np.mean([A.SC[("learned", q), e, m, k]["mae"].mean() for m in ("A1", "54E")]) for q in n], marker="o", ms=3.5, lw=1.5, color=c, label=e)      # noqa: E701
        b.set_xscale("log"); b.set_ylim(0); b.axvline(128, color=MUT, lw=.8, ls=":"); ax_(b, "images in the batch", "mean error" if j == 0 else "", f"Error, encoder {k}"); b.set_xticks((64, 256, 1024)); b.set_xticklabels(("64", "256", "1024")); b.minorticks_off()
    X[0].legend(loc="lower right", handletextpad=.1); f.legend(*X[3].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.72, -.16)); save(f, "fig3_estimated_and_true")


def f4():
    f, X = plt.subplots(1, 4, figsize=(9, 2.3), gridspec_kw=dict(wspace=.38, width_ratios=[1, 1, 1.35, 1.35]))
    for j, k in enumerate((1, 2)):
        a = X[j]; fn = A.FN[k]
        for m in ("A1", "54E"): a.scatter(A.TRU[m, k].ravel(), A.acc(m, f"h{k}", fn, 1).ravel(), s=13, color=MC[m], edgecolor="white", lw=.4, label=m)      # noqa: E701
        ax_(a, "true overlap", "accuracy (%), 100 % labels" if j == 0 else "", f"{fn.capitalize()}, encoder {k}"); b = X[2 + j]; W = ("share", "plus", "rank", "rank_plus"); L = ("share", "share\n+ overlap", "share\n+ rank", "share, rank\n+ overlap")
        for i, m in enumerate(("A1", "54E")):
            v = [O[f"robust|{m}|{k}|100 %"][q] for q in W]; b.bar(np.arange(4) + (i - .5) * .38, np.maximum(v, 0), .35, color=MC[m])
            for x, y in enumerate(v): b.text(x + (i - .5) * .38, max(y, 0) + .015, f"{y:.2f}".lstrip("0"), ha="center", fontsize=5.6)      # noqa: E701
        b.set_xticks(range(4), L, fontsize=5.8); b.set_ylim(0, 1.12); b.grid(axis="y", color=GRID, lw=.6); b.set_axisbelow(True); b.set_title(f"R2 on a new seed, encoder {k}")
    X[0].legend(loc="lower left", handletextpad=.1); save(f, "fig4_overlap_and_accuracy")


def f5():
    f, X = plt.subplots(1, 3, figsize=(7.8, 2.7), gridspec_kw=dict(wspace=.25)); rows = [(m, k, p) for m in ("A1", "54E") for k in (1, 2) for p in ("C", "R", f"U{k}")]
    def pts(a, get, c, mk, dy, lb):      # noqa: E306
        for i, r in enumerate(rows): q = get(*r); a.plot([min(q["seeds"]), max(q["seeds"])], [i + dy] * 2, color=c, lw=1.2); a.plot(q["mean"], i + dy, mk, color=c, ms=5, mec="white", mew=.5, label=lb if i == 0 else None)      # noqa: E701,E702
    G = lambda e, q: lambda m, k, p: O[f"gradient|{m}|{k}|{p}|base"][e][q]; pts(X[0], G(BEST, "oracle"), "#1baf7a", "o", -.15, "true groups, same batch"); pts(X[0], G(BEST, "batches"), INK, "s", .15, "two batches"); pts(X[1], G(BEST, "share"), "#eb6834", "o", 0, "with the gradient of B/V")      # noqa: E731
    E = lambda a, q: lambda m, k, p: O[f"effect|{m}|{k}|{p}|{a} | learned"][q]["cosine"]; pts(X[2], E(BEST, "overlap"), INK, "s", -.22, "true overlap"); pts(X[2], E(BEST, "shape"), "#2a78d6", "o", 0, "share of shape"); pts(X[2], E(BEST, "own"), "#eb6834", "D", .22, "own private share")      # noqa: E731
    for a, t in zip(X, ("Agreement of the gradient", "Against the share B/V", "One step, new images")): a.axvline(0, color=MUT, lw=.8); a.set_yticks(range(len(rows)), [f"{m} enc. {k}, {p}" for m, k, p in rows] if a is X[0] else []); a.set_ylim(len(rows) - .4, -.6); a.set_xlim(-1.05, 1.05); ax_(a, "cosine", "", t); a.legend(fontsize=6, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=1)      # noqa: E701,E702
    save(f, "fig5_gradients")


def f6():
    f, X = plt.subplots(2, 1, figsize=(7.2, 4.1), sharex=True, gridspec_kw=dict(hspace=.3)); rows = [("P", "C")] + [(m, p) for m in ("A1", "54E") for p in ("C", "R", "U1", "U2")]; C = (CO["deformation"], CO["texture"], CO["interactions"], CO["residual"])
    for a, k in zip(X, (1, 2)):
        for i, (m, p) in enumerate(rows):
            v = O[f"overlap|{m}|h{k}|{p}"]; w, pt = v["omega"]["mean"], [max(q["mean"], 0) for q in v["parts"]]; own, oth = (pt[0], pt[1]) if k == 1 else (pt[1], pt[0]); z = np.array([own, oth, pt[2], pt[3]]); z = z / z.sum() * w; b = 0
            for h, c in zip(z, C): a.bar(i, h, .62, bottom=b, color=c, edgecolor="white", lw=.7); b += h      # noqa: E701,E702
            a.plot([i - .38, i + .38], [v["random"]["mean"]] * 2, color=INK, lw=1.4); a.text(i - .36, w + .015, f"{w:.2f}", ha="right", va="top", fontsize=6.5); a.plot([i] * 3, v["omega"]["seeds"], "o", ms=2, color=INK)
        a.set_ylim(0, 1.1); ax_(a, "", "overlap", f"Encoder {k}"); a.grid(axis="x", visible=False)
    X[1].set_xticks(range(len(rows)), [f"{m}\n{p}" for m, p in rows]); f.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in C] + [plt.Line2D([], [], color=INK, lw=1.4)], ["with deformation", "with texture", "with interactions", "with the residual", "random labels"], loc="lower center", ncol=5, bbox_to_anchor=(.5, -.05)); save(f, "fig6_models")


for g in (f1, f2, f3, f4, f5, f6): g()      # noqa: E701
print("figures written")
