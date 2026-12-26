"""Exp80: figures.   python3 fig80.py [folder]      -> figures/EXP80_*.png|pdf"""
import json, os, sys      # noqa: E401

import matplotlib
matplotlib.use("Agg"); H = os.path.dirname(os.path.abspath(__file__)); import tables80 as T      # noqa: E402,E702      (reads the folder argument, writes the tables)
sys.argv = ["fig80", "none"]; import fig_paper69 as G      # noqa: E402,E702      ("none": it only lends its style)
import numpy as np      # noqa: E402

plt, Line2D, K = G.plt, G.Line2D, T.K; INK, MUT, GRID, BLUE, ORANGE, AQUA, LG = G.INK, G.MUT, G.GRID, G.BLUE, G.ORANGE, G.AQUA, G.LG; CL = {"A1": BLUE, "54E": ORANGE}; D, DS, S, C, R, U1, U2, PF = T.D, T.DS, T.S, T.C, T.R, T.U1, T.U2, T.PF; os.makedirs(os.path.join(H, "figures"), exist_ok=True); VX = (("centroid", C), ("R", R), ("U1", U1), ("U2", U2))
def save(f, n): [f.savefig(os.path.join(H, "figures", f"EXP80_{n}.{e}"), dpi=170, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f); print(n, flush=True)      # noqa: E302,E702
def grid(a): a.grid(color=GRID, lw=.6); a.set_axisbelow(True)      # noqa: E302,E702


# 1 AV-MNIST
if "av" in DS:
    f, A = plt.subplots(1, 3, figsize=(11.5, 3.5), layout="constrained"); a = A[0]
    for m in T.MD:
        v = T.ge("av", m, 1, "var_h"); l_ = np.array([D["av", d][m]["exp74"]["test"][:, 1] for d in S("av")]); a.scatter(v, l_, s=14, color=CL[m], alpha=.35, lw=0); a.scatter(v.mean(0), l_.mean(0), s=44, color=CL[m], edgecolors="white", zorder=3)
        if m == "54E": [a.annotate(n, (v.mean(0)[p], l_.mean(0)[p]), xytext=(6, 6) if n != "centroid" else (-14, -14), textcoords="offset points", fontsize=8) for n, p in VX]      # noqa: E701
    a.set_xscale("log"); a.set_xlabel("variance of the image encoder output (after normalisation)"); a.set_ylabel("U1 loss on new recordings"); a.set_title("16 preferences (small dots: seeds)", fontsize=9.5); grid(a)
    for a, p, n in ((A[1], C, "at the centroid"), (A[2], U1, "at U1")):
        for m in T.MD:
            for sp, ls in (("test", "-"), ("train", (0, (3, 2)))):
                y = np.array([[D["av", d]["snapshots"][m, e][sp]["loss"][p, 1] for e in (10, 30, 50, 70, 100)] for d in S("av")]); a.plot((10, 30, 50, 70, 100), y.mean(0), color=CL[m], ls=ls, lw=2, marker="o", ms=5, mec="white")
                if sp == "test": a.fill_between((10, 30, 50, 70, 100), y.min(0), y.max(0), color=CL[m], alpha=.12, lw=0)      # noqa: E701
        a.axvline(20, color=MUT, lw=.8, ls=(0, (2, 3))); a.set_title(f"U1 loss during training, {n}", fontsize=9.5); a.set_xlabel("epoch (dotted line: penalty starts)"); grid(a)
    h = [A[k].get_ylim() for k in (1, 2)]; [A[k].set_ylim(min(q[0] for q in h), max(q[1] for q in h)) for k in (1, 2)]; f.legend(handles=[*[Line2D([], [], color=CL[m], lw=2, marker="o", label=m) for m in T.MD], Line2D([], [], color=MUT, lw=2, label="new recordings"), Line2D([], [], color=MUT, lw=2, ls=(0, (3, 2)), label="training recordings")], loc="outside lower center", ncol=4, frameon=False, fontsize=8.5); save(f, "avmnist_U1_loss_and_concentration")

# 2 multiplication
f, A = plt.subplots(2, len(DS), figsize=(3.7 * len(DS) + .6, 5.6), layout="constrained", squeeze=False, sharex=True); X = (1., .5, .1, .01); ST = {"a magnitude": (AQUA, "s"), "b no renormalisation": ("#8a63c9", "^"), "c concentration": (ORANGE, "o")}
for j, (s, n) in enumerate(DS.items()):
    for i, (q, gn) in enumerate((([(R, 0), (R, 1)], "at R"), ([(U1, 0), (U2, 1)], "at the own unique vertex"))):
        a = A[i, j]
        for v, (c, mk) in ST.items(): y = np.array([[np.mean([z[p, k, 0] for p, k in q]) for z in T.te(s, "A1", ("s", 1.) if x == 1 else (v, x), "penalty, bandwidth kept")] for x in X]); a.plot(X, y.mean(1), color=c, marker=mk, lw=2, ms=6, mec="white"); a.fill_between(X, y.min(1), y.max(1), color=c, alpha=.12, lw=0)      # noqa: E701,E702
        a.set_xscale("log"); a.invert_xaxis(); a.set_xticks(X, [f"{x:g}" for x in X]); a.minorticks_off(); grid(a); a.set_title(f"{n}, {gn}", fontsize=9.5); j == 0 and a.set_ylabel("penalty / gamma"); i and a.set_xlabel("factor")
f.suptitle("A1 outputs multiplied by a factor: only concentration changes the penalty in the trained network", fontsize=10.5); f.legend(handles=[Line2D([], [], color=c, marker=mk, lw=2, label=l_) for (c, mk), l_ in zip(ST.values(), ("norm multiplied, then normalised (trained network)", "multiplied, not renormalised (hypothetical)", "distance to the mean multiplied"))], loc="outside lower center", ncol=3, frameon=False, fontsize=8.5); save(f, "penalty_under_multiplication")

# 3 matched concentration
f, A = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained"); KY = (("a1", "A1", BLUE), ("a1c", "A1 set to the variance of 54E", AQUA), ("e54", "54E", ORANGE), ("e54e", "54E set to the variance of A1", "#8a63c9"))
for a, gn in zip(A, ("R heavier than own U", "own U heavier than R")):
    for j, s in enumerate(DS):
        for i, (q, _, c) in enumerate(KY): v = T.FR[s, gn, "test"][q]; x = j + (i - 1.5) * .2; a.bar(x, np.mean(v), .18, color=c); a.scatter([x] * len(v), v, s=9, color=INK, alpha=.7, zorder=3, lw=0); a.text(x, max(v) + (.012 if gn[0] == "R" else .004), f"{np.mean(v):.2f}" if gn[0] == "R" else f"{np.mean(v):.3f}", ha="center", fontsize=6.5)      # noqa: E701,E702
    a.set_xticks(range(len(DS)), DS.values()); a.set_ylim(0, .7 if gn[0] == "R" else .175); a.set_title(f"Preferences with {gn}", fontsize=9.5); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
A[0].set_ylabel("penalty / gamma, held-out pairs"); f.legend(handles=[G.Patch(color=c, label=l_) for _, l_, c in KY], loc="outside lower center", ncol=2, frameon=False, fontsize=8.5); save(f, "matched_concentration")

# 4 preprocessing
TS = [(s, t) for s in DS for t in ("deformation", "texture", "digit", "genres") if any(k[:2] == (s, t) for k in T.SP)]; PR = list(dict.fromkeys(k[2] for k in T.SP)); f, A = plt.subplots(1, len(TS), figsize=(2.7 * len(TS) + 2, 3.3), layout="constrained", sharey=True, squeeze=False)
for a, (s, t) in zip(A[0], TS):
    for i, p in enumerate(PR):
        for m, o in (("A1", -.13), ("54E", .13)): v = T.SP[s, t, p, m]["span"]; a.scatter(v, [i + o] * len(v), s=12, color=CL[m], alpha=.45, lw=0); a.scatter(np.mean(v), i + o, s=52, color=CL[m], edgecolors="white", zorder=3)      # noqa: E701,E702
    a.set_yticks(range(len(PR)), PR); a.axvline(0, color=MUT, lw=.8); a.set_title(f"{DS[s]}: {t if t != 'genres' else 'mean AP'}", fontsize=9.5); a.set_xlabel("reproducible span, points"); grid(a)
A[0, 0].invert_yaxis(); f.legend(handles=[Line2D([], [], marker="o", ls="", color=CL[m], ms=7, label=m) for m in T.MD], loc="outside lower center", ncol=2, frameon=False); save(f, "span_after_preprocessing")

# 5 normalised spectra
f, A = plt.subplots(len(DS), 4, figsize=(12, 2.6 * len(DS) + .6), layout="constrained", squeeze=False); VC = (INK, ORANGE, BLUE, AQUA)
for r, (s, n) in zip(A, DS.items()):
    for a, (m, k) in zip(r, ((m, k) for m in T.MD for k in (1, 2))):
        for (nm, p), c in zip(VX, VC): y = T.ge(s, m, k, "spectrum_h")[:, p].mean(0); y = np.sqrt(y); q = y > 1e-5; a.plot(np.arange(1, len(y) + 1)[q], y[q], color=c, lw=1.8)      # noqa: E701,E702
        a.set_yscale("log"); a.set_xscale("log"); a.set_ylim(1e-3, 1.2); a.set_title(f"{n}, {m}, encoder {k}", fontsize=9.5); grid(a)
    r[0].set_ylabel("singular value / root of total variance")
[a.set_xlabel("component") for a in A[-1]]; f.legend(handles=[Line2D([], [], color=c, lw=2, label=n) for (n, _), c in zip(VX, VC)], loc="outside lower center", ncol=4, frameon=False); save(f, "normalised_spectra")

# 6 contraction and label variance
f, A = plt.subplots(1, len(DS) * 2, figsize=(3.1 * len(DS) * 2, 3.5), layout="constrained", squeeze=False); LC = {"shape": INK, "deformation": BLUE, "texture": AQUA, "digit": INK, "genres": INK}
for j, (s, n) in enumerate(DS.items()):
    for k in (1, 2):
        a = A[0, 2 * j + k - 1]; g = [D[s, d]["54E"]["geometry"][k] for d in S(s)]; tot = np.array([np.log10(np.array(q["var_h"]) / q["var_h"][C]) for q in g]); x = np.arange(3); W = .22
        ts = [t for t in g[0]["explained"] if not (s == "tri" and t == ("texture" if k == 1 else "deformation"))]; a.bar(x - W, tot[:, [R, U1, U2]].mean(0), W * .92, color=LG)
        for i, t in enumerate(ts): e = np.array([[np.log10(max(q["explained"][t][p][1], 1e-12) / max(q["explained"][t][C][1], 1e-12)) for p in (R, U1, U2)] for q in g]); z_ = e.min(0) < -5; e = np.where(z_, -3.2, e); [a.text(x[p] + i * W, -3.3, "not\nmeasurable", ha="center", va="top", fontsize=7) for p in np.flatnonzero(z_)]; z_.any() and a.set_ylim(-3.9, .7); a.bar(x + i * W, e.mean(0), W * .92, color=LC[t]); [a.scatter(x + i * W, v, s=7, color=MUT, zorder=3, lw=0) for v in e]      # noqa: E701,E702
        a.axhline(0, color=MUT, lw=.8); a.set_xticks(x, ("R", "U1", "U2")); a.set_title(f"{n}, encoder {k}", fontsize=9.5); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
A[0, 0].set_ylabel("log10 variance, preference / centroid"); f.suptitle("54E: equal bars would mean an isotropic contraction", fontsize=10.5); f.legend(handles=[G.Patch(color=LG, label="total variance"), G.Patch(color=INK, label="explained by shape, digit or genres"), G.Patch(color=BLUE, label="by deformation"), G.Patch(color=AQUA, label="by texture")], loc="outside lower center", ncol=4, frameon=False, fontsize=8.5); save(f, "total_and_label_variance")

# 7 CKA
f, A = plt.subplots(2, len(DS) * 2, figsize=(2.5 * len(DS) * 2 + .6, 5.6), layout="constrained", squeeze=False); O = np.argsort([(-PF[p, 0], -PF[p, 1]) [0] * 10 - PF[p, 1] for p in range(16)]); lab = [K.nm(p) for p in O]
for j, (s, n) in enumerate(DS.items()):
    for k in (1, 2):
        for i, m in enumerate(T.MD): a = A[i, 2 * j + k - 1]; z = np.mean([D[s, d]["cka"][k][16 * i:16 * i + 16, 16 * i:16 * i + 16] for d in S(s)], 0)[np.ix_(O, O)]; h = a.imshow(z, cmap=G.CM, vmin=0, vmax=1); a.set_title(f"{n}, {m}, encoder {k}", fontsize=9); a.set_xticks([]); a.set_yticks(range(16) if j == 0 and k == 1 else [], lab if j == 0 and k == 1 else [], fontsize=5.5)      # noqa: E701,E702
c = f.colorbar(h, ax=A, shrink=.6, aspect=25, pad=.01); c.outline.set_visible(False); f.suptitle("Similarity between preferences without scale (linear CKA; order: from R at the top to U2)", fontsize=10.5); save(f, "cka_between_preferences")
