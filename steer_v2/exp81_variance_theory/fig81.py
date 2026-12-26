"""Figures 1-8 of Exp81-84.   python3 fig81.py [1 2 ...]   -> figures/fig<k>_*.png, .pdf"""
import json, os, sys      # noqa: E401

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, ".."); F = os.path.join(H, "figures"); INK, MUT, GRID, BLUE, ORANGE, AQUA, VIO = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a", "#8a63c9"; SEQ = LinearSegmentedColormap.from_list("b", ["#e8f0fb", "#2a78d6", "#0d2f5c"]); DIV = LinearSegmentedColormap.from_list("d", [BLUE, "#e9e8e3", ORANGE])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "pdf.fonttype": 42})
J = lambda *p: json.load(open(os.path.join(P, *p))); want = set(sys.argv[1:]) or set("12345678")      # noqa: E731


def save(f, n): f.savefig(os.path.join(F, n + ".png"), dpi=200, bbox_inches="tight", facecolor="white"); f.savefig(os.path.join(F, n + ".pdf"), bbox_inches="tight", facecolor="white"); plt.close(f)      # noqa: E701,E702


S82 = json.load(open(os.path.join(P, "..", "icml_outputs", "exp82", "sim82.json"))); KN = {"linear": ("Linear", MUT, "o"), "gauss": ("Gaussian", AQUA, "s"), "poly2": ("Squared", VIO, "^"), "combo": ("Composite (54E)", ORANGE, "D")}

if "1" in want:
    r = np.random.default_rng(3); C = np.array([[0, 0], [3.2, .5], [1.3, 2.7]]); co = (BLUE, AQUA, VIO); Z = [c + r.normal(size=(9, 2)) * (.62, .4) for c in C]; al = np.vstack(Z); mu = al.mean(0); f, ax = plt.subplots(1, 3, figsize=(10.2, 2.9))
    for a, t in zip(ax, ("Total V", "Within W: same neighbourhood", "Between B = V − W")):
        a.set_title(t); a.set_xticks([]); a.set_yticks([]); a.grid(False); [a.spines[s].set_visible(False) for s in a.spines]; a.set_aspect("equal")
        for z, c in zip(Z, co): a.scatter(*z.T, s=26, color=c, edgecolor="white", lw=.8, zorder=3, alpha=.35 if a is ax[2] else 1)      # noqa: E701
    for p in al: ax[0].plot(*zip(mu, p), color=MUT, lw=.6, alpha=.6)      # noqa: E701
    ax[0].scatter(*mu, marker="X", s=80, color=INK, zorder=4)
    for z, c in zip(Z, co):
        m = z.mean(0); [ax[1].plot(*zip(m, p), color=c, lw=.8, alpha=.7) for p in z]; ax[1].scatter(*m, marker="X", s=70, color=c, edgecolor=INK, lw=.7, zorder=4); ax[2].plot(*zip(mu, m), color=INK, lw=1.4); ax[2].scatter(*m, marker="X", s=110, color=c, edgecolor=INK, lw=.7, zorder=4)
    ax[2].scatter(*mu, marker="X", s=80, color=INK, zorder=5)
    for a, t in zip(ax, ("all pairs of images", "lowered when λR > λUi\n(images with similar references come together)", "lowered when λUi > λR\n(what the other modality explains is removed)")): a.text(.5, -.03, t, transform=a.transAxes, ha="center", va="top", color=MUT, fontsize=8)      # noqa: E701
    f.text(.5, -.09, "Illustration with simulated points. Points: outputs of encoder i. Colour: neighbourhood defined by the other modality. \nIn STEER the neighbourhoods are soft and overlap; W and B are measured in the kernel space.", ha="center", fontsize=7.5, color=MUT); save(f, "fig1_within_and_between")

if "2" in want:
    f, ax = plt.subplots(1, 3, figsize=(10.4, 3.5), sharex=True, sharey=True)
    for a, (n, t) in zip(ax, (("1 ideal copies", "Exact neighbours (same S)"), ("2 neighbours in S", "Neighbours found from S itself"), ("2 neighbours in z2", "Neighbours found from modality 2"))):
        a.plot([0, 1], [0, 1], color=INK, lw=1, ls="--", zorder=1); a.set_title(t); a.set_xlabel("True shared share B/V")
        for k, (lb, c, m) in KN.items(): x = [q["res"][k]["share"] for q in S82[n]]; y = [q["res"][k]["est_share"] for q in S82[n]]; e = [q["res"][k]["sd"] for q in S82[n]]; a.errorbar(x, y, e, color=c, marker=m, ms=5, lw=1.4, mec="white", mew=.6, elinewidth=.9, label=lb)      # noqa: E701,E702
    ax[0].set_ylabel("Estimated share"); ax[0].legend(fontsize=7.5, loc="upper left"); ax[0].text(.97, .04, "identity", transform=ax[0].transAxes, ha="right", color=MUT, fontsize=7.5); f.text(.5, -.05, "Simulation, continuous S, 128 pairs per batch, 1/16 of the batch as neighbours. Bars: SD over 200 repetitions.", ha="center", fontsize=7.5, color=MUT); f.tight_layout(); save(f, "fig2_true_and_estimated_shared_share")

E3 = J("exp83_trifeature_oracle", "tables", "exp83.json") if want & set("3456") else None; LV = (0., .05, .1, .2, .3, .4, .5, .75, 1.); PNL = (("A1", 1, "R", "A1, encoder 1"), ("A1", 2, "R", "A1, encoder 2"), ("54E", 1, "R", "54E at R, encoder 1"), ("54E", 1, "U", "54E at U1, encoder 1"))
gb = lambda m, k, v, kd, q: np.array([E3["B"][f"{m}|{k}|{v}|{kd}|{l_}"][q] for l_ in LV])      # noqa: E731
if "3" in want:
    f, ax = plt.subplots(1, 4, figsize=(12, 3.2))
    for a, (m, k, v, t) in zip(ax, PNL):
        x = gb(m, k, v, "random", "delta").mean(1); o = gb(m, k, v, "random", "oracle").mean(1); a.plot(x, gb(m, k, v, "random", "bound").mean(1), color=MUT, ls=":", lw=1.6, label="Worst-case bound δ/V"); a.plot(x, 15 / 14 * x * o, color=INK, ls="--", lw=1.2, label="Predicted, random errors")
        for kd, c, mk, lb in (("random", BLUE, "o", "Random wrong images"), ("same private factor", ORANGE, "D", "Images sharing the private factor")): e = gb(m, k, v, kd, "err"); d_ = gb(m, k, v, kd, "delta").mean(1); a.fill_between(d_, e.min(1), e.max(1), color=c, alpha=.18, lw=0); a.plot(d_, e.mean(1), color=c, marker=mk, ms=4.5, mec="white", mew=.5, lw=1.3, label=lb)      # noqa: E701,E702
        a.set_title(t); a.set_xlabel("Contamination δ"); top = max(gb(m, k, v, z, "err").max() for z in ("random", "same private factor")); a.set_ylim(-.03 * top, 1.35 * top)
    ax[0].set_ylabel("Absolute error of W/V"); h, l_ = ax[0].get_legend_handles_labels(); f.legend(h, l_, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.1), fontsize=8); f.text(.5, -.14, "TriFeature, held-out pairs. Bands: range of three seeds. Vertical scales differ; the bound leaves the frame where it is large.", ha="center", fontsize=7.5, color=MUT); f.tight_layout(); save(f, "fig3_contamination_and_error")

if "4" in want:
    f, ax = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for a, (m, k, v, t) in zip(ax, PNL):
        a.axhline(0, color=MUT, lw=.8); a.axvline(14 / 15, color=INK, lw=1, ls="--")
        for kd, c, mk, lb in (("random", BLUE, "o", "Random wrong images"), ("same private factor", ORANGE, "D", "Images sharing the private factor")):
            d_ = gb(m, k, v, kd, "delta").mean(1); e = gb(m, k, v, kd, "cos_pooled"); a.fill_between(d_, e.min(1), e.max(1), color=c, alpha=.18, lw=0); a.plot(d_, e.mean(1), color=c, marker=mk, ms=4.5, mec="white", mew=.5, lw=1.4, label=lb + ", summed over batches"); a.plot(d_, gb(m, k, v, kd, "cos_batch").mean(1), color=c, lw=1.1, ls=":", label=lb + ", one batch")
        a.set_title(t); a.set_xlabel("Contamination δ"); a.set_ylim(-1.05, 1.08)
    ax[0].set_ylabel("Cosine with the oracle gradient"); ax[0].text(.91, -.95, "sign change\npredicted", ha="right", fontsize=7, color=MUT); h, l_ = ax[0].get_legend_handles_labels(); f.legend(h, l_, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.1), fontsize=7.5); f.tight_layout(); save(f, "fig4_contamination_and_gradient")

if "5" in want:
    import pickle
    PR = np.array(pickle.load(open(os.path.join(P, "..", "icml_outputs", "exp83", "54E_s42.pkl"), "rb"))["prefs"], float); xy = np.stack([PR[:, 2] + .5 * PR[:, 0], np.sqrt(3) / 2 * PR[:, 0]], 1); f = plt.figure(figsize=(12, 6.2)); gs = f.add_gridspec(2, 4, width_ratios=(1, 1, 1, 1.05), wspace=.25, hspace=.3)
    for i, k in enumerate((1, 2)):
        d = E3[f"h|combo|54E|{k}"]; ex, ln = np.array(d["exact"]), np.array(d["learned"])
        for j, (v, t, cm, lo, hi) in enumerate(((ex.mean(0), "True shape neighbours", SEQ, 0, 1), (ln.mean(0), "Learned neighbours", SEQ, 0, 1), ((ln - ex).mean(0), "Learned − true", DIV, -.1, .1))):
            a = f.add_subplot(gs[i, j]); a.axis("off"); a.set_aspect("equal"); a.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color=MUT, lw=.9, zorder=1); s = a.scatter(*xy.T, c=v, cmap=cm, vmin=lo, vmax=hi, s=165, edgecolor="white", lw=1, zorder=3); a.set_title(f"Enc. {k}: {t.lower()}" if j == 0 else t, fontsize=8.5, loc="center")
            for (x, y), z in zip(xy, v): a.text(x, y - .085, f"{z:.2f}" if j < 2 else f"{z:+.2f}", ha="center", va="top", fontsize=6.3)      # noqa: E701
            a.text(.5, .955, "R", ha="center", fontsize=9); a.text(-.09, .0, "U1", ha="right", va="center", fontsize=9); a.text(1.09, 0, "U2", ha="left", va="center", fontsize=9); a.set_xlim(-.2, 1.2); a.set_ylim(-.17, 1.03); f.colorbar(s, ax=a, orientation="horizontal", fraction=.045, pad=.02, aspect=28).ax.tick_params(labelsize=7)
        a = f.add_subplot(gs[i, 3]); a.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
        for m, c, mk in (("A1", BLUE, "o"), ("54E", ORANGE, "D"), ("E70", AQUA, "s"), ("E71", VIO, "^")): q = E3[f"h|combo|{m}|{k}"]; a.scatter(np.ravel(q["exact"]), np.ravel(q["learned"]), s=17, color=c, marker=mk, edgecolor="white", lw=.4, label={"E70": "Exp70", "E71": "Exp71"}.get(m, m), zorder=3)      # noqa: E701,E702
        a.set_xlabel("B/V, true shape"); a.set_ylabel("B/V, learned"); a.set_title(f"Encoder {k}, all seeds", fontsize=8.5); a.legend(fontsize=7.5, loc="upper left")
    save(f, "fig5_oracle_and_learned_across_the_simplex")

if "6" in want and "D" in E3:
    f, ax = plt.subplots(2, 4, figsize=(12.4, 6)); T6 = ((1, "B/V", "shape", "h1", "Shape, h1"), (1, "W/V", "deformation", "h1", "Deformation, h1"), (2, "B/V", "shape", "h2", "Shape, h2"), (2, "W/V", "texture", "h2", "Texture, h2"))
    for i, m in enumerate(("A1", "54E")):
        for j, (k, sh, t, r, tt) in enumerate(T6):
            a = ax[i, j]; d = E3["D"][f"{m}|{k}|{sh}|{t}|{r}|100 %"]
            for s, (c, mk) in enumerate(((BLUE, "o"), (ORANGE, "D"), (AQUA, "s"))): a.scatter(d["x"][s], d["acc"][s], s=24, color=c, marker=mk, edgecolor="white", lw=.5, label=f"seed {42 + s}")      # noqa: E701
            a.set_title(f"{m}: {tt}", fontsize=9); a.set_xlabel(f"{sh} of encoder {k}, learned neighbours"); a.text(.97, .06, "accuracy constant:\nno correlation" if np.isnan(d["spearman"]).any() else f"Spearman {np.mean(d['spearman']):+.2f}\n({min(d['spearman']):+.2f} to {max(d['spearman']):+.2f})", transform=a.transAxes, ha="right", fontsize=7.5, color=INK)
            lo, hi = min(map(min, d["acc"])), max(map(max, d["acc"])); g_ = max(hi - lo, 3); a.set_ylim(lo - .35 * g_, hi + .15 * g_)
        ax[i, 0].set_ylabel("Linear probe accuracy, %")
    ax[0, 0].legend(fontsize=7.5, loc="upper left"); f.text(.5, -.02, "TriFeature, 3,000 held-out pairs, 100 % of the labels. One point per preference and seed. Correlations: inside each seed, mean and range. Scales differ between panels.", ha="center", fontsize=7.5, color=MUT); f.tight_layout(); save(f, "fig6_shares_and_accessibility")

if "7" in want:
    f, ax = plt.subplots(2, 4, figsize=(12.4, 5.8), sharey=True); T7 = (("3 reference noise", "noise", "Noise SD of the reference", "Noise in the reference"), ("4 private variation of the reference", "d", "Private variation of modality 2", "Private content of the reference"), ("10 fraction", "frac", "Neighbours, fraction of the batch", "Neighbourhood size"), ("10 n, fixed fraction", "n", "Pairs in the batch", "Batch size, fixed fraction"), ("10 n, 8 neighbours", "n", "Pairs in the batch", "Batch size, 8 neighbours"), ("10 dimension", "dim", "Dimension of S", "Dimension"), ("5 corr S U1", "rsu", "Correlation of S and U1", "Shared and private correlated"), ("6 corr U1 U2, no shared part", "ruu", "Correlation of U1 and U2", "No shared factor, U1 and U2 correlated"))
    for a, (n, v, xl, t) in zip(ax.flat, T7):
        x = [q["cfg"][v] for q in S82[n]]
        for k in ("linear", "combo"): lb, c, m = KN[k]; y = np.array([q["res"][k]["est_share"] for q in S82[n]]); e = np.array([q["res"][k]["sd"] for q in S82[n]]); a.plot(x, [q["res"][k]["share"] for q in S82[n]], color=c, ls="--", lw=1.2, label=f"{lb}, true"); a.errorbar(x, y, e, color=c, marker=m, ms=5, mec="white", mew=.6, lw=1.4, elinewidth=.9, label=f"{lb}, estimated")      # noqa: E701,E702
        a.set_title(t, fontsize=9); a.set_xlabel(xl)
        if v in ("frac", "n", "dim"): a.set_xscale("log", base=2)      # noqa: E701
    for a in ax[:, 0]: a.set_ylabel("Shared share B/V")      # noqa: E701
    h, l_ = ax[0, 0].get_legend_handles_labels(); f.legend(h, l_, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.05)); f.text(.5, -.075, "Simulation, 200 repetitions per point, bars: SD.", ha="center", fontsize=7.5, color=MUT); f.tight_layout(); save(f, "fig7_sensitivity")

if "8" in want:
    E4 = J("exp84_cross_dataset_neighbours", "tables", "exp84.json"); N = (("tri", "TriFeature"), ("C_mosei_multitask", "MOSEI, CoMM pipeline"), ("F_mosei_multitask", "MOSEI, FactorCL pipeline"), ("own_mosei_multitask", "MOSEI, ours"), ("av", "AV-MNIST"), ("mm", "MM-IMDb")); f, ax = plt.subplots(1, 4, figsize=(12.4, 3.1), sharey=True); y = np.arange(len(N))[::-1]; mean2 = lambda s, q: np.mean([E4[f"{s}|A1"][f"{q}{k}"] for k in (1, 2)], 0)      # noqa: E731
    for i, (s, _) in enumerate(N):
        for a, v in ((ax[0], mean2(s, "bv")), (ax[1], np.mean([E4[f"{s}|A1"][f"grad{k}"][z] for k in (1, 2) for z in "RU"], 0))): a.plot([min(v), max(v)], [y[i]] * 2, color=BLUE, lw=2); a.scatter(np.mean(v), y[i], color=BLUE, s=42, edgecolor="white", zorder=3, label="ordinary batches" if a is ax[0] and i == 0 else None)      # noqa: E701,E702
        if E4[f"{s}|A1"]["len1"]: ax[0].scatter(np.mean(mean2(s, "len")), y[i], marker="s", facecolor="none", edgecolor=INK, s=75, lw=1.2, zorder=4, label="batches of equal length" if s == "C_mosei_multitask" else None)      # noqa: E701
        q = E4[f"{s}|54E"]; ax[2].scatter(q["span"], [y[i]] * len(q["span"]), s=22, color=ORANGE, alpha=.55, edgecolor="white"); ax[2].scatter(np.mean(q["span"]), y[i], marker="|", s=190, color=INK, lw=2); rr = np.array(q["rho"], float); ax[3].scatter(rr, [y[i]] * len(rr), s=22, color=ORANGE, alpha=.55, edgecolor="white"); ax[3].scatter(np.nanmean(rr), y[i], marker="|", s=190, color=INK, lw=2)
    ax[0].set_yticks(y, [n for _, n in N]); [a.tick_params(axis="y", colors=INK, length=0) for a in ax]; ax[0].legend(fontsize=7, loc="lower right"); ax[3].axvline(0, color=MUT, lw=.8)
    for a, t, x in zip(ax, ("Explained by the neighbours", "Gradient stability", "Span of 54E", "Same ranking across seeds"), ("B/V, without penalty (A1)", "Cosine between two batches (A1)", "Best − worst preference, points", "Rank correlation of preferences")): a.set_title(t, fontsize=9); a.set_xlabel(x)      # noqa: E701,E702
    f.text(.5, -.07, "Blue: mean and range of three seeds. Orange: one point per task; bar: mean over tasks. Units of the span differ between datasets. Descriptive: four datasets, six pipelines.", ha="center", fontsize=7.5, color=MUT); f.tight_layout(); save(f, "fig8_datasets")
print("done", sorted(want))
