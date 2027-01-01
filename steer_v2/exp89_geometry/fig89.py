"""Exp89: the figures of the report.   python3 fig89.py  -> figures/exp89_fig<N>_*.pdf|png"""
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker; import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                  # noqa: E402
from scipy.stats import norm                                        # noqa: E402

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "..", "icml_outputs", "exp89"); O = json.load(open(os.path.join(D, "results.json"))); RM = json.load(open(os.path.join(D, "removal.json"))); INK, MUT, GRID = "#1f1f1e", "#6b6a64", "#ecebe6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
CO = {"shape": "#2a78d6", "deformation": "#eb6834", "texture": "#1baf7a", "interactions": "#8a63c9", "residual": "#cfcdc4"}; FAC = ("shape", "deformation", "texture"); S3 = (42, 43, 44); V = {"shape": "R", "deformation": "U1", "texture": "U2"}
save = lambda f, n: ([f.savefig(os.path.join(H, "figures", f"exp89_{n}.{e}"), dpi=200, bbox_inches="tight") for e in ("pdf", "png")], plt.close(f))      # noqa: E731
parts = lambda k, q="mean": (lambda v: np.array([v[0], v[1], v[2], sum(v[3:7]), v[7]]))(O["anova"][k][q])      # noqa: E731
ROW = [("CLIP-style", "CLIP|cat|C"), ("GMC", "GMC|cat|C"), ("CoMM", "CoMM|cat|C"), ("FactorCL", "FactorCL|cat|C"), ("SimCLR", "SimCLR|cat|C"), ("P", "P|four heads|C"), ("A1, centroid", "A1|four heads|C"), ("54E, centroid", "54E|four heads|C"), ("54E, R vertex", "54E|four heads|R"), ("54E, U1 vertex", "54E|four heads|U1"), ("54E, U2 vertex", "54E|four heads|U2")]
ENC = [("A1 h1, centroid", "A1|h1|C"), ("54E h1, centroid", "54E|h1|C"), ("54E h1, R vertex", "54E|h1|R"), ("54E h1, U1 vertex", "54E|h1|U1"), ("A1 h2, centroid", "A1|h2|C"), ("54E h2, centroid", "54E|h2|C"), ("54E h2, R vertex", "54E|h2|R"), ("54E h2, U2 vertex", "54E|h2|U2")]


def bars(ax, rows, q):
    for i, (n, k) in enumerate(rows):
        x = 0
        for c, v in zip(CO, parts(k, q)): v = 100 * max(v, 0); ax.barh(i, v, left=x, color=CO[c], edgecolor="white", lw=.8, height=.72); x += v      # noqa: E701,E702
    ax.set_yticks(range(len(rows)), [n for n, _ in rows]); ax.set_ylim(len(rows) - .5, -.5); ax.tick_params(length=0); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)


def f1():
    f, A = plt.subplots(2, 2, figsize=(7.2, 5.2), gridspec_kw=dict(height_ratios=[11, 8], hspace=.38, wspace=.08), sharey="row")
    for r, rows in enumerate((ROW, ENC)): bars(A[r, 0], rows, "mean"); bars(A[r, 1], rows, "share"); A[r, 0].set_xlim(0, 100); A[r, 1].set_xlim(0, 100)      # noqa: E701,E702
    A[0, 0].set_title("Absolute variance (x100), joint outputs"); A[0, 1].set_title("Share of the variance (%)"); A[1, 0].set_title("Absolute variance (x100), one encoder"); A[1, 1].set_title("Share of the variance (%)")
    f.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in CO.values()], ["shape", "deformation", "texture", "interactions", "residual (unlabelled)"], loc="lower center", ncol=5, bbox_to_anchor=(.5, -.01)); save(f, "fig1_variance_decomposition")


def simplex(ax, val, fmt, cm, lim):
    """R top, U1 left, U2 right"""
    P = [k for k in val]; xy = {}
    for p in P: q = {"C": (1 / 3,) * 3, "R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1)}.get(p) or tuple(float(v) for v in p[1:].split("_")); xy[p] = (q[2] + q[0] / 2, q[0] * .87) if p != "C" else (.95, .80)      # noqa: E701,E702
    x = np.array([xy[p] for p in P]); v = np.array([val[p] for p in P]); s = ax.scatter(*x.T, c=v, cmap=cm, s=330, vmin=lim[0], vmax=lim[1], edgecolors=[INK if p == "C" else "white" for p in P], linewidths=.8)
    for p, (a, b), w in zip(P, x, v): ax.text(a, b, format(w, fmt), ha="center", va="center", fontsize=6.3, color="white" if (w - lim[0]) / (lim[1] - lim[0] + 1e-12) > .55 else INK)      # noqa: E701
    [ax.text(a, b, t, ha="center", va="center", fontsize=7.5, color=MUT) for a, b, t in ((.5, 1.02, "R"), (-.03, -.15, "U1"), (1.03, -.15, "U2"), (.95, .97, "centroid"))]; ax.set_xlim(-.14, 1.14); ax.set_ylim(-.22, 1.08); ax.axis("off"); return s


def f2():
    f, A = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=.18, wspace=.05)); PF = sorted({k.split("|")[2] for k in O["anova"] if k.startswith("54E|four")}); cm = {c: matplotlib.colors.LinearSegmentedColormap.from_list(c, ["#f7f6f2", CO[c], "#16314f" if c == "shape" else "#6e2408" if c == "deformation" else "#0a4a33"]) for c in FAC}
    for r, m in enumerate(("A1", "54E")):
        for j, c in enumerate(FAC): al = [100 * O["anova"][f"{z}|four heads|{p}"]["mean"][j] for z in ("A1", "54E") for p in PF]; simplex(A[r, j], {p: 100 * O["anova"][f"{m}|four heads|{p}"]["mean"][j] for p in PF}, ".0f" if j == 0 else ".1f", cm[c], (min(al), max(al))); A[r, j].set_title(f"{m}: {c}")      # noqa: E701,E702
    save(f, "fig2_variance_landscapes")


def f3():
    f, A = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=.36)); mk = {"54E": ("o", "#eb6834"), "A1": ("s", "#2a78d6"), "P": ("D", INK), "FactorCL": ("^", "#8a63c9"), "CoMM": ("v", "#1baf7a"), "GMC": ("P", "#b08a00"), "CLIP": ("X", "#c2447a"), "SimCLR": ("<", MUT)}
    for ax, c in zip(A, FAC):
        for k, q in O["class"].items():
            m, rep, p, t = k.split("|")
            if t != c or rep != ("four heads" if m in ("P", "A1", "54E") else "cat"): continue      # noqa: E701
            b, w = np.mean(q["between"]), np.mean(q["within"])
            if b > 0: big = p == "C" or p == V[c]; ax.scatter(w, b, marker=mk[m][0], s=34 if big else 10, color=mk[m][1], alpha=1 if big else .45, edgecolors=INK if p == V[c] else "white", lw=.9 if p == V[c] else .4, zorder=3)      # noqa: E701,E702
        ax.set_xscale("log"); ax.set_yscale("log"); x = np.array(ax.get_xlim()); y = ax.get_ylim()
        for r in (.01, .1, 1, 10, 100): ax.plot(x, r * x, color=GRID, lw=.7, zorder=0)      # noqa: E701
        ax.set_xlim(x); ax.set_ylim(y); ax.set_title(c); ax.set_xlabel("within-class scatter")
    A[0].set_ylabel("between-class scatter"); f.legend([plt.Line2D([], [], marker=v[0], color=v[1], ls="", ms=5) for v in mk.values()], [{"CLIP": "CLIP-style"}.get(k, k) for k in mk], ncol=8, loc="lower center", bbox_to_anchor=(.5, -.14), columnspacing=1, handletextpad=.2); save(f, "fig3_class_geometry")


def f4():
    K = [("P", "P", "C"), ("A1, centroid", "A1", "C"), ("54E, centroid", "54E", "C"), ("54E, R", "54E", "R"), ("54E, U1", "54E", "U1"), ("54E, U2", "54E", "U2")]; f, A = plt.subplots(1, 6, figsize=(7.4, 1.75), gridspec_kw=dict(wspace=.12))
    for i, (ax, (n, m, p)) in enumerate(zip(A, K)):
        q = {k: np.mean(v) for k, v in O[f"overlap|{m}|four heads|{p}"].items()}; M = np.array([[q[f"{a} split half"] if f"{a} split half" in q else q[f"{a}|split half"] if a == b else q.get(f"{a}|{b}", q.get(f"{b}|{a}")) for b in FAC] for a in FAC]); ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f7f6f2", "#2a78d6", "#16314f"]), vmin=0, vmax=1)
        [ax.text(y, x, f"{M[x, y]:.2f}", ha="center", va="center", fontsize=6.8, color="white" if M[x, y] > .45 else INK) for x in range(3) for y in range(3)]; ax.set_xticks(range(3), ["S", "D", "T"]); ax.set_yticks(range(3), ["S", "D", "T"] if i == 0 else [""] * 3); ax.tick_params(length=0); ax.set_title(n, fontsize=7.6); ax.set_xlabel(f"chance {q['chance']:.2f}", fontsize=7, color=MUT); [s.set_visible(False) for s in ax.spines.values()]
    save(f, "fig4_subspace_overlap")


def f5():
    import analyse89 as A_
    Q = [("V_f", "between-class scatter of the target"), ("J_f in subspace", "separation ratio in the factor subspace"), ("discriminant ratio", "separation ratio, linear discriminant")]; f, A = plt.subplots(3, 3, figsize=(7.2, 6.2), gridspec_kw=dict(hspace=.5, wspace=.3)); CS = ("#eb6834", "#a8401a", "#f2a27e")
    for r, c in enumerate(FAC):
        for j, (k, lab) in enumerate(Q):
            ax = A[r, j]
            for m, cols in (("A1", ("#9fb9d6",) * 3), ("54E", CS)):
                for s, col in zip(S3, cols): z = [A_.quantities(A_.G[m, s, "four heads", p], c, .05)[k] for p in A_.PREF]; y = [100 * A_.AC[m, s, "heads", p, c, .05][2] for p in A_.PREF]; ax.scatter(z, y, s=13, color=col, edgecolors="white", lw=.3, label=f"{m}, seed {s}")      # noqa: E701,E702
            ax.set_xscale("log"); c == "shape" and j == 0 and (ax.set_xticks([.2, .3, .5, .7], ["0.2", "0.3", "0.5", "0.7"]), ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())); e = O[f"link|54E|four heads|{c}|0.05"][k]["spearman"]; ax.set_title(f"{c}   rank corr. {np.mean(e):.2f}", fontsize=8); ax.set_xlabel(lab, fontsize=7.2); ax.grid(color=GRID, lw=.5)
        A[r, 0].set_ylabel("accuracy, 5 % labels (%)")
    save(f, "fig5_geometry_and_accuracy")


def f6():
    f, A = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw=dict(wspace=.42, width_ratios=[1, 1, 1.25])); N = ("shape", "deformation", "texture", "interactions", "residual")
    for ax, (k, t) in zip(A, (("54E|h1|U1", "Encoder 1: centroid to U1"), ("54E|h2|U2", "Encoder 2: centroid to U2"))):
        q = [O["change|" + k][n] for n in N]
        for i, (n, c) in enumerate(zip(N, q)): ax.barh(i, c["mean"], color=CO[n], height=.62); ax.plot(c["seeds"], [i] * 3, "o", ms=2.6, color=INK)      # noqa: E701,E702
        ax.set_yticks(range(5), N); ax.invert_yaxis(); ax.axvline(0, color=MUT, lw=.7); ax.set_title(t); ax.set_xlabel("change of variance (x100)"); ax.grid(axis="x", color=GRID, lw=.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    A[1].set_yticklabels([]); ax = A[2]; ac = O["accuracy_all"]; i = 0; tk = []
    for c, v in (("deformation", "U1"), ("texture", "U2")):
        for fr, l_ in ((.05, "5 %"), (1.0, "100 %")):
            b = [100 * ac[f"54E|{s}|heads|C|{c}|{fr}"][2] for s in S3]; r = [100 * RM[f"54E_s{s}_shape|heads|{c}|{fr}"][1] - x for s, x in zip(S3, b)]; w = [100 * ac[f"54E|{s}|heads|{v}|{c}|{fr}"][2] - x for s, x in zip(S3, b)]
            for d, z, h, n in ((-.19, r, "#b9b7ad", "shape deleted after training"), (.19, w, CO[c], "trained vertex")): ax.bar(i + d, np.mean(z), .34, color=h); ax.plot([i + d] * 3, z, "o", ms=2.6, color=INK)      # noqa: E701,E702
            tk.append(f"{c[:3]}.\n{l_}"); i += 1
    ax.set_xticks(range(4), tk); ax.tick_params(axis="x", length=0); ax.axhline(0, color=MUT, lw=.7); ax.set_ylabel("gain over the centroid (points)"); ax.set_title("Is deleting shape enough?"); ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True); ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#b9b7ad", CO["deformation"], CO["texture"])], ["shape deleted after training", "trained vertex U1", "trained vertex U2"], fontsize=6.3, loc="upper left", bbox_to_anchor=(-.02, 1.02)); ax.set_ylim(-4, 19); save(f, "fig6_acquisition_and_suppression")


def f7():
    import analyse89 as A_
    f, A = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(wspace=.34)); L = [("C", INK, "centroid"), ("R", CO["shape"], "R"), ("U1", CO["deformation"], "U1"), ("U2", CO["texture"], "U2")]
    for ax, rep, t in ((A[0], "h1", "54E, encoder 1"), (A[1], "h2", "54E, encoder 2")):
        for p, c, n in L: z = np.mean([A_.G["54E", s, rep, p]["spectrum"]["spectrum"][:100] for s in S3], 0); ax.plot(np.arange(1, 101), z, color=c, lw=1.5, label=f"{n} (rank {np.mean([A_.G['54E', s, rep, p]['spectrum']['erank'] for s in S3]):.0f})")      # noqa: E701,E702
        z = np.mean([A_.G["A1", s, rep, "C"]["spectrum"]["spectrum"][:100] for s in S3], 0); ax.plot(np.arange(1, 101), z, color=MUT, lw=1, ls="--", label=f"A1 (rank {np.mean([A_.G['A1', s, rep, 'C']['spectrum']['erank'] for s in S3]):.0f})"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-5, 1); ax.set_title(t); ax.set_xlabel("component"); ax.legend(fontsize=6.3, loc="lower left"); ax.grid(color=GRID, lw=.5)
    [q.set_ylim(1e-8, 1) for q in A[:2]]; A[0].set_ylabel("share of the variance"); ax = A[2]; a, b, c = pickle.load(open(os.path.join(D, "formula.pkl"), "rb"))
    for m, h in ((1, "#9fc5ef"), (4, "#5f9fe2"), (8, "#2a78d6"), (24, "#16314f")): i = [j for j, q in enumerate(c) if q[2] == m]; ax.scatter(100 * a[i], 100 * b[i], s=5, color=h, label=f"{m} per class", lw=0)      # noqa: E701,E702
    ax.plot([45, 100], [45, 100], color=MUT, lw=.8); ax.set_xlabel("predicted accuracy (%)"); ax.set_ylabel("observed accuracy (%)"); ax.set_title("Few-label formula"); ax.legend(fontsize=6.3, markerscale=2); ax.grid(color=GRID, lw=.5); save(f, "fig7_spectra_and_formula")


[g() for g in (f1, f2, f3, f4, f5, f6, f7)]; print(sorted(os.listdir(os.path.join(H, "figures"))))
