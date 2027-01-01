"""Exp88: the ten figures.   python3 fig88.py [numbers]   -> figures/exp88_fig<N>_*.pdf|png"""
import json, os, sys      # noqa: E401

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap as LC         # noqa: E402

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import an88 as A                                                   # noqa: E402

INK, MUT, GRID = "#1f1f1e", "#6b6a64", "#ecebe6"; FC = {"P": "#8a63c9", "A1": "#2a78d6", "54E": "#eb6834"}; AQ = "#1baf7a"; col = lambda v: AQ if v == "54E_FixedStd" else FC[A.CF(v)]; S_ = A.SD; M = np.mean; BL = LC.from_list("b", ["#eef4fc", "#2a78d6", "#123a6b"])      # noqa: E731
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
SJ = lambda: json.load(open(os.path.join(H, "tables", "json", "summary.json")))      # noqa: E731


def ax_(a, x="", y="", t="", ax="both"): a.grid(color=GRID, lw=.6, axis=ax); a.set_axisbelow(True); a.set_xlabel(x); a.set_ylabel(y); a.set_title(t)      # noqa: E702
def save(f, n): [f.savefig(os.path.join(H, "figures", f"exp88_{n}.{e}"), dpi=200, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)      # noqa: E302,E702


def simplex(ax, v, fmt, lim, cm=BL):
    """v: 16 values in the order of the grid; R top, U1 left, U2 right; centroid outside"""
    G = A.GR; x = np.c_[G[:, 2] + G[:, 0] / 2, G[:, 0] * .87]; x[15] = (.97, .80); s = ax.scatter(*x.T, c=v, cmap=cm, s=230, vmin=lim[0], vmax=lim[1], edgecolors=["white"] * 15 + [INK], linewidths=.8)
    for (a, b), w in zip(x, v): ax.text(a, b, format(w, fmt), ha="center", va="center", fontsize=5.6, color="white" if (w - lim[0]) / (lim[1] - lim[0] + 1e-12) > .5 else INK)      # noqa: E701
    [ax.text(a, b, t, ha="center", va="center", fontsize=7, color=MUT) for a, b, t in ((.5, 1.03, "R"), (-.03, -.17, "U1"), (1.03, -.17, "U2"), (.97, 1.0, "centroid"))]; ax.set_xlim(-.16, 1.2); ax.set_ylim(-.25, 1.1); ax.axis("off"); return s


def f1():
    f, X = plt.subplots(4, 1, figsize=(7.4, 4.3)); R = [("No standardisation (P, A1, 54E)", "raw output h", None, "L2 norm"), ("P-Std", "raw output h", "batch statistics\none preference only, with gradient", "L2 norm"), ("FixedStd", "raw output h($\\lambda$)", "batch statistics at the CENTROID\nsame for all preferences, no gradient", "L2 norm"), ("PrefStd", "raw output h($\\lambda$)", "batch statistics at $\\lambda$\none pair per preference, with gradient", "L2 norm")]
    for a, (t, h, z, n) in zip(X, R):
        a.set_xlim(0, 100); a.set_ylim(0, 10); a.axis("off"); a.text(0, 9.6, t, fontweight="bold", va="top"); B = [(0, 15, "encoder, base\n+ adapters($\\lambda$)" if t != "P-Std" else "encoder\n(no adapters)", "#eef4fc")] + [(21, 12, h, "white")] + ([(38, 30, z, "#fdeee7")] if z else []) + [(73, 9, n, "white"), (87, 13, "heads r, u" if t == "P-Std" else "heads r, u;\npenalty (54E)", "#eef4fc")]
        for x, w, s, c in B: a.add_patch(plt.Rectangle((x, 1), w, 5.6, fc=c, ec=MUT, lw=.7)); a.text(x + w / 2, 3.8, s, ha="center", va="center", fontsize=6.2)      # noqa: E701,E702
        for (x, w, *_), (y, *_) in zip(B, B[1:]): a.annotate("", (y, 3.8), (x + w, 3.8), arrowprops=dict(arrowstyle="->", lw=.8, color=INK))      # noqa: E701
    f.subplots_adjust(hspace=.12); save(f, "fig1_architectures")


def dyn(v): return [dict(np.load(os.path.join(A.X, "dyn", f"{v}_s{s}.npz"))) for s in S_]      # noqa: E302


def f2():
    f, X = plt.subplots(2, 3, figsize=(7.6, 4.4), gridspec_kw=dict(wspace=.42, hspace=.55)); MD = ("A1", "A1_PrefStd", "54E", "54E_FixedStd", "54E_PrefStd")
    for v in MD:
        D = dyn(v); e = D[0]["epochs"]; ls = (0, (4, 2)) if v == "A1_PrefStd" or v == "54E_PrefStd" else "-"
        for a, y in ((X[0, 0], [d["loss"][:, 3, 1] for d in D]), (X[0, 1], [d["norm"][:, 0, 3] for d in D]), (X[0, 2], [d["rank"][:, 0, 0] for d in D])): y = np.array(y); a.plot(e, y.mean(0), color=col(v), ls=ls, lw=1.6); [a.plot(e, q, color=col(v), ls=ls, lw=.5, alpha=.45) for q in y]      # noqa: E701,E702
    for a, t, y in zip(X[0], ("TriFeature\nL_U1 at the centroid", "TriFeature\nraw norm, encoder 1", "TriFeature\nrank at R, encoder 1"), ("held-out loss", "length of h at the centroid", "effective rank")): ax_(a, "epoch", y, t); a.set_yscale("log"); a.axvline(40, color=MUT, lw=.8, ls=":")      # noqa: E701,E702
    for a, d, p, k, t in ((X[1, 0], "av", ("exp72", "avmnist"), "U1", "AV-MNIST\nL_U1 at the centroid"), (X[1, 1], "mm", ("exp67", "mmimdb"), "U1", "MM-IMDb\nL_U1 at the centroid"), (X[1, 2], "mm", ("exp67", "mmimdb"), "R", "MM-IMDb\nL_R at the centroid")):
        for v in MD:
            y = []
            for s in S_: L = [x for x in json.load(open(os.path.join(A.TREE(v), p[0], "exp58", "runs", p[1], f"{A.CF(v)}_s{s}", "train_log.json"))) if x["kind"] == "validation"]; e = [x["epoch"] for x in L]; y.append([x["validation_loss_centroid"][k] for x in L])      # noqa: E701,E702
            y = np.array(y); ls = (0, (4, 2)) if v in ("A1_PrefStd", "54E_PrefStd") else "-"; a.plot(e, y.mean(0), color=col(v), ls=ls, lw=1.6, marker="o", ms=3); [a.plot(e, q, color=col(v), ls=ls, lw=.5, alpha=.45) for q in y]
        ax_(a, "epoch", "validation loss", t); a.axvline(20, color=MUT, lw=.8, ls=":")
    f.legend([plt.Line2D([], [], color=col(v), ls=(0, (4, 2)) if v in ("A1_PrefStd", "54E_PrefStd") else "-", lw=1.6) for v in MD] + [plt.Line2D([], [], color=MUT, ls=":", lw=.8)], [A.N[v] for v in MD] + ["penalty starts"], loc="lower center", ncol=6, bbox_to_anchor=(.5, -.06), handlelength=2.6); save(f, "fig2_training_dynamics")


def f3():
    J = SJ(); f, X = plt.subplots(2, 3, figsize=(7.6, 4.3), sharex=True, gridspec_kw=dict(wspace=.3, hspace=.28)); PM = (("R", "^", "#eb6834"), ("U1", "o", "#2a78d6"), ("C", "s", "#6b6a64"))
    for j, d in enumerate(A.DS):
        for i, (q, y) in enumerate((("var", "variance after the L2 norm"), ("rank", "effective rank, same output"))):
            a = X[i, j]
            for x, v in enumerate(A.V):
                for p, mk, c in PM:
                    k = f"{d}|{v}|1|{q}|{p}"
                    if k in J: a.scatter(x + {"R": -.18, "U1": 0, "C": .18}[p], J[k], marker=mk, color=c, s=26, edgecolor="white", lw=.5)      # noqa: E701
            ax_(a, "", y if j == 0 else "", A.DS[d] if i == 0 else "", "y"); a.set_xticks(range(7), [A.N[v].replace(" (plain)", "") for v in A.V], rotation=55, ha="right"); q == "rank" and a.set_yscale("log"); q == "var" and a.set_ylim(-.04, 1.08)
    f.legend([plt.Line2D([], [], ls="", marker=m, color=c, ms=5) for _, m, c in PM], ["at R", "at U1", "at the centroid"], loc="lower center", ncol=3, bbox_to_anchor=(.5, -.16)); save(f, "fig3_concentration")


def f4():
    f, X = plt.subplots(2, 4, figsize=(7.8, 4.1), gridspec_kw=dict(wspace=.05, hspace=.2))
    for i, (d, k, l_) in enumerate((("tri", 1, (0, 1)), ("mm", 1, (0, .25)))):
        for j, v in enumerate(("A1_PrefStd", "54E", "54E_FixedStd", "54E_PrefStd")):
            nat = "std" if "Std" in v else "none"; S = np.array([A.mech(d, v, s)["shares"][nat].mean(0)[k - 1] for s in S_]); simplex(X[i, j], (S[:, 2] / S[:, 0]).mean(0), ".2f", l_)
            i == 0 and X[i, j].set_title(A.N[v], pad=8)
        X[i, 0].text(-.3, .4, f"{A.DS[d]}\nencoder {k}", rotation=90, ha="center", va="center", fontsize=8)
    save(f, "fig4_shared_share_over_preferences")


def land(s, b, v, t): return np.array(json.load(open(os.path.join(H, "tables", "json", s + ".json")))["budgets"][b]["models"][v]["test"])[:, :, t].mean(0)      # noqa: E302


def f5():
    f, X = plt.subplots(3, 4, figsize=(7.8, 6), gridspec_kw=dict(wspace=.05, hspace=.22))
    for i, (t, n, b, l_) in enumerate(((0, "shape, 5-10 %", "few", (60, 100)), (1, "deformation, 100 %", "all", (10, 82)), (2, "texture, 100 %", "all", (10, 75)))):
        for j, v in enumerate(("A1_PrefStd", "54E", "54E_FixedStd", "54E_PrefStd")): simplex(X[i, j], land("tri", b, v, t), ".0f", l_); i == 0 and X[i, j].set_title(A.N[v], pad=8)      # noqa: E701,E702
        X[i, 0].text(-.3, .4, n, rotation=90, ha="center", va="center", fontsize=8)
    save(f, "fig5_trifeature_landscapes")


def f6():
    f = plt.figure(figsize=(7.8, 5.2)); g = f.add_gridspec(2, 4, height_ratios=(1, 1.25), hspace=.35, wspace=.06)
    for j, v in enumerate(("A1", "54E", "54E_FixedStd", "54E_PrefStd")): a = f.add_subplot(g[0, j]); simplex(a, land("mm", "all", v, -1), ".1f", (56.5, 61.5)); a.set_title(A.N[v], pad=8)      # noqa: E701,E702
    J = json.load(open(os.path.join(H, "tables", "json", "mm.json"))); C = json.load(open(os.path.join(H, "tables", "json", "contrast_mm.json")))["budgets"]["all"]["scores"]; B = J["budgets"]["all"]; K = B["kept"][:-1]; s = np.array(B["baselines"]["SimCLR"]["seeds"]).mean(0)[K]; a = f.add_subplot(g[1, :]); o = np.argsort(-s)
    for v, mk in (("P", "o"), ("P_Std", "D"), ("54E", "^"), ("54E_PrefStd", "s")):
        y = np.array(B["models"][v]["score"]["v1"]).mean(0)[K] if v in B["models"] else np.array(C[v + "|heads"]["centroid"]).mean(0)[K]; a.scatter(range(len(K)), (y - s)[o], marker=mk, s=20, facecolor=col(v) if "Std" in v else "white", edgecolor=col(v), lw=1, label=A.N[v])
    a.axhline(0, color=INK, lw=.8); ax_(a, "", "average precision minus SimCLR", "Genres, ordered by the score of SimCLR"); a.set_xticks(range(len(K)), [J["tasks"][K[i]] for i in o], rotation=55, ha="right"); a.legend(ncol=4, loc="lower left", fontsize=7); save(f, "fig6_mmimdb")


def f7():
    f, X = plt.subplots(1, 3, figsize=(7.6, 2.5), gridspec_kw=dict(wspace=.38)); n = [A.N[v].replace(" (plain)", "") for v in A.V]; L = {v: A.loss("av", v) for v in A.V}
    for a, i, t in ((X[0], 1, "L_U1, held-out"), (X[1], 2, "L_U2, held-out")):
        for x, v in enumerate(A.V): a.scatter([x] * 3, L[v][:, -1, i], color=col(v), s=20, edgecolor="white", lw=.4); a.plot([x - .25, x + .25], [L[v][:, -1, i].mean()] * 2, color=col(v), lw=1.6)      # noqa: E701,E702
        ax_(a, "", "loss at the centroid", t, "y"); a.set_xticks(range(7), n, rotation=55, ha="right"); a.set_ylim(0)
    C = json.load(open(os.path.join(H, "tables", "json", "contrast_av.json")))["budgets"]["all"]; a = X[2]
    for x, v in enumerate(A.V): y = np.array(C["scores"][v + "|heads"]["v1"])[:, 0]; a.scatter([x] * 3, y, color=col(v), s=20, edgecolor="white", lw=.4); a.plot([x - .25, x + .25], [y.mean()] * 2, color=col(v), lw=1.6)      # noqa: E701,E702
    a.axhline(M(C["baselines"]["FactorCL"]["seeds"]), color=MUT, lw=.8, ls=":"); a.text(6.5, M(C["baselines"]["FactorCL"]["seeds"]) + .03, "FactorCL", ha="right", fontsize=6.5, color=MUT); ax_(a, "", "accuracy, selected preference", "Digit, 100 % of the labels", "y"); a.set_xticks(range(7), n, rotation=55, ha="right"); save(f, "fig7_avmnist_stability")


def f8():
    f, X = plt.subplots(1, 4, figsize=(7.9, 2.35), gridspec_kw=dict(wspace=.42))
    for a, (s, t, n) in zip(X, (("tri", 1, "TriFeature\ndeformation"), ("tri", 2, "TriFeature\ntexture"), ("mm", -1, "MM-IMDb\nmean AP"), ("av", 0, "AV-MNIST\ndigit"))):
        C = json.load(open(os.path.join(H, "tables", "json", f"contrast_{s}.json")))["budgets"]["all"]; q = lambda v, h: np.array(C["scores"][v + "|heads"][h])[:, t]      # noqa: E731
        for v in A.V: y = q(v, "v1"); z = q(v, "span") if v[0] != "P" else np.zeros(3); a.errorbar(z.mean(), y.mean(), xerr=[[z.mean() - z.min()], [z.max() - z.mean()]], yerr=[[y.mean() - y.min()], [y.max() - y.mean()]], fmt="s" if "Std" in v else "o", color=col(v), mfc=col(v) if "Std" in v else "white", ms=5, lw=.8)      # noqa: E701,E702
        b = max(C["baselines"], key=lambda k: M(np.array(C["baselines"][k]["seeds"])[:, t])); m = M(np.array(C["baselines"][b]["seeds"])[:, t]); a.axhline(m, color=MUT, lw=.8, ls=":"); a.text(.98, m, b, transform=a.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.2, color=MUT); ax_(a, "reproducible span", "selected score" if s == "tri" and t == 1 else "", n)
    f.legend([plt.Line2D([], [], ls="", marker="s" if "Std" in v else "o", color=col(v), mfc=col(v) if "Std" in v else "white", ms=5) for v in A.V], [A.N[v] for v in A.V], loc="lower center", ncol=7, bbox_to_anchor=(.5, -.17), columnspacing=1, handletextpad=.2); save(f, "fig8_score_against_span")


def f9():
    J = SJ(); f, X = plt.subplots(1, 4, figsize=(7.8, 2.4), gridspec_kw=dict(wspace=.32)); CN = ("as trained", "encoder only", "statistics only", "no std", "wrong stats"); CC = ("#1f1f1e", "#eb6834", "#2a78d6", "#a9a79c", "#a9a79c")
    for a, (d, t, n) in zip(X, (("tri", "deformation", "TriFeature\ndeformation"), ("tri", "texture", "TriFeature\ntexture"), ("mm", "genres", "MM-IMDb\nmean AP"), ("av", "digit", "AV-MNIST\ndigit"))):
        y = [J[f"{d}|cond|h1h2|{t}|refit|{c}"][0] for c in "ABCDE"]; a.bar(range(5), y, color=CC, width=.72); [a.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3) for i, v in enumerate(y)]; ax_(a, "", "range over the preferences" if d == "tri" and t == "deformation" else "", n, "y"); a.set_xticks(range(5), CN, rotation=50, ha="right")
    save(f, "fig9_encoder_or_statistics")


def f10():
    J = SJ(); f, X = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(wspace=.18), sharey=True); PC = {"C": "#6b6a64", "R": "#eb6834", "own": "#2a78d6"}
    for a, u in zip(X, ("u1", "u2")):
        for x, v in enumerate(A.V):
            for i, p in enumerate(("C", "R", "own")):
                if v[0] == "P" and p != "C": continue      # noqa: E701
                z = J[f"shape|{v}|{u}|{dict(own='U' + u[1]).get(p, p)}"]; b = x + (i - 1) * .24 if v[0] != "P" else x; a.scatter(b, z[0], color=PC[p], s=24, edgecolor="white", lw=.4, zorder=3); a.scatter(b, z[2], facecolor="white", edgecolor=PC[p], s=18, lw=1, zorder=3); a.plot([b, b], [z[0], z[2]], color=PC[p], lw=.8)
        a.axhline(6.7, color=MUT, lw=.8, ls=":"); a.text(6.4, 8, "chance", fontsize=6.3, color=MUT, ha="right"); ax_(a, "", "shape accuracy, 3,000 images" if u == "u1" else "", f"Head {u}", "y"); a.set_ylim(0, 104); a.set_xticks(range(7), [A.N[v].replace(" (plain)", "") for v in A.V], rotation=45, ha="right")
    f.legend([plt.Line2D([], [], ls="", marker="o", color=PC[p], ms=5) for p in PC] + [plt.Line2D([], [], ls="", marker="o", color=INK, mfc="white", ms=5)], ["centroid", "R", "own private vertex", "open: MLP probe"], loc="lower center", ncol=4, bbox_to_anchor=(.5, -.24)); save(f, "fig10_shape_in_unique_heads")


if __name__ == "__main__":
    os.makedirs(os.path.join(H, "figures"), exist_ok=True)
    for n in (sys.argv[1:] or map(str, range(1, 11))): globals()["f" + n](); print("figure", n, flush=True)
