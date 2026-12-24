"""Exp57: six figures (vector PDF, PNG, and the plotted numbers as CSV) and the label-efficiency tables.   python3 fig57.py --data <icml_outputs/exp57> --out <this folder>"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); F, T = os.path.join(a.out, "figures"), os.path.join(a.out, "tables"); [os.makedirs(d, exist_ok=True) for d in (F, T)]
R = {k: json.load(open(os.path.join(a.data, f"{k}.json"))) for k in ("spectra", "pcs", "labels", "noise", "align")}; M = ("P", "A1", "C1", "54E", "54B"); COL = dict(zip(M, ("#898781", "#2a78d6", "#1baf7a", "#eb6834", "#4a3aa7"))); MK = dict(zip(M, "sovD^")); INK = "#52514e"; ENC = (("h1", "U1", "deformation"), ("h2", "U2", "texture"))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": .5, "lines.linewidth": 1.6, "lines.markersize": 4, "pdf.fonttype": 42, "legend.frameon": False})
held = lambda x: 100 * (x["heldout"] if "heldout" in x else x["linear"]["heldout"])      # noqa: E731


def finish(fig, name, rows, leg=None):
    if leg is not None:
        h, l_ = leg.get_legend_handles_labels(); fig.legend(h, l_, loc="lower center", ncol=min(6, len(l_)))
    fig.tight_layout(rect=(0, .07 if leg is not None else 0, 1, 1)); [fig.savefig(os.path.join(F, f"{name}.{e}"), dpi=170) for e in ("pdf", "png")]; plt.close(fig); w = csv.writer(open(os.path.join(F, f"{name}.csv"), "w")); w.writerows(rows)


g = {(x["model"], x["pref"], x["rep"]): x for x in R["spectra"]}; fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.4), sharex=True, sharey=True); rows = [["encoder", "preference", "model", "component", "eigenvalue"]]
for i, (b, u, _) in enumerate(ENC):
    for j, p in enumerate(("C", "R", u)):
        for m in M:
            e = np.array(g[m, p, b]["eig"] if (m, p, b) in g else [])[:128]
            if len(e): ax[i, j].plot(np.arange(1, len(e) + 1), np.maximum(e, 1e-9), color=COL[m], label=m); rows += [[b, p, m, k + 1, v] for k, v in enumerate(e)]      # noqa: E701
        ax[i, j].set(xscale="log", yscale="log", ylim=(1e-7, 1), title=f"{b} at {p}")
[q.set_xlabel("principal component") for q in ax[1]]; [q.set_ylabel("variance") for q in ax[:, 0]]; finish(fig, "fig1_spectra", rows, ax[0, 0])

g = {(x["model"], x["pref"], x["rep"], x["k"], x["task"]): x for x in R["pcs"] if x["basis"] == "own" and x["part"] == "first"}; fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.8), sharex=True, sharey=True); rows = [["encoder", "preference", "model", "factor", "components", "linear", "mlp"]]; KS = (4, 8, 16, 32, 64, 128, 256)
for i, (b, u, t) in enumerate(ENC):
    for j, (q, n) in enumerate(((t, "requested"), ("shape", "not requested"))):
        for m in M[1:]:
            y = [g[m, u, b, k, q] for k in KS]; ax[i, j].plot(KS, [held(v) for v in y], color=COL[m], marker=MK[m], label=m); rows += [[b, u, m, q, k, held(v), 100 * v["mlp"]["heldout"]] for k, v in zip(KS, y)]
        ax[i, j].set(xscale="log", title=f"{b} at {u}: {q} ({n})", ylim=(0, 103)); ax[i, j].set_xticks(KS, KS); ax[i, j].minorticks_off()
[q.set_xlabel("first k principal components") for q in ax[1]]; [q.set_ylabel("linear accuracy, held-out") for q in ax[:, 0]]; finish(fig, "fig2_wanted_unwanted_by_dimension", rows, ax[0, 0])

L = R["labels"]; TR = ("original", "standardised", "rotation", "rotation_standardised", "whitened", "pca95", "pca99"); fr = sorted({x["frac"] for x in L}); A = {}
for x in L:
    A.setdefault((x["model"], x["pref"], x["rep"], x["transform"], x["task"], x["frac"]), []).append((100 * x["heldout"], 100 * x["test"], x["dim"]))
A = {k: (np.mean([v[0] for v in q]), np.std([v[0] for v in q], ddof=1) if len(q) > 1 else 0, np.mean([v[1] for v in q]), q[0][2]) for k, q in A.items()}
fig, ax = plt.subplots(2, 4, figsize=(9.2, 4.6), sharex=True, sharey="row"); rows = [["encoder", "preference", "transform", "model", "factor", "label fraction", "dimensions", "heldout", "sd subsets", "test"]]
for i, (b, u, t) in enumerate(ENC):
    for j, tr in enumerate(("original", "standardised", "whitened", "pca95")):
        for m in M:
            p = "C" if m == "P" else u; y = [A[m, p, b, tr, t, f] for f in fr]; ax[i, j].errorbar([100 * f for f in fr], [v[0] for v in y], yerr=[v[1] for v in y], color=COL[m], marker=MK[m], label=m, elinewidth=.8); rows += [[b, p, tr, m, t, f, v[3], v[0], v[1], v[2]] for f, v in zip(fr, y)]
        ax[i, j].set(xscale="log", title=f"{t}, {tr.replace('pca95', 'PCA 95 % of variance')}"); ax[i, j].set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"]); ax[i, j].minorticks_off()
[q.set_xlabel("labels, %") for q in ax[1]]; [q.set_ylabel("accuracy, held-out") for q in ax[:, 0]]; finish(fig, "fig3_label_efficiency_by_transform", rows, ax[0, 0])

g = {(x["model"], x["pref"], x["rep"]): x for x in R["spectra"]}; pts = {p: (1 / 3, 1 / 3, 1 / 3) if p == "C" else dict(R=(1, 0, 0), U1=(0, 1, 0), U2=(0, 0, 1)).get(p) or tuple(float(v) for v in p[1:].split("_")) for p in {x["pref"] for x in R["spectra"]}}; fig, ax = plt.subplots(2, 4, figsize=(9.2, 4.8)); rows = [["encoder", "model", "factor", "preference", "share of variance between classes, %"]]
for i, (b, u, t) in enumerate(ENC):
    for j, (m, q) in enumerate(((m, q) for m in ("A1", "54E") for q in (t, "shape"))):
        P = sorted(pts); xy = np.array([(pts[p][2] + pts[p][0] / 2, pts[p][0] * .866) for p in P]); v = [100 * g[m, p, b][f"eta_{q}"] for p in P]; ax[i, j].scatter(*xy.T, c=v, cmap="Blues", vmin=0, vmax=100, s=260, edgecolor="#c3c2b7", linewidth=.6); [ax[i, j].text(x, y, f"{z:.0f}", ha="center", va="center", fontsize=6.5, color="white" if z > 55 else "#0b0b0b") for (x, y), z in zip(xy, v)]; [ax[i, j].text(x, y, n, ha="center", color=INK) for x, y, n in ((-.1, -.14, "U1"), (1.1, -.14, "U2"), (.5, .98, "R"))]
        ax[i, j].set(xlim=(-.2, 1.2), ylim=(-.2, 1.08), title=f"{m}, {b}: {q}"); ax[i, j].axis("off"); rows += [[b, m, q, p, z] for p, z in zip(P, v)]
finish(fig, "fig4_factor_variance_over_simplex", rows)

g = {(x["model"], x["rep"], x["pref"], x["task"]): x for x in R["align"]}; fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8), sharey=True); rows = [["encoder", "preference", "model", "factor", "probe", "heldout", "test"]]; PR = (("fixed", "trained at centroid", "#cde2fb"), ("aligned", "the same after rotation", "#86b6ef"), ("pooled", "pooled over preferences", "#2a78d6"), ("refit", "refitted", "#0d366b"))
for i, (b, u, t) in enumerate(ENC):
    for j, (p, q) in enumerate(((u, t), ("R", "shape"))):
        for k, (kind, lab, c) in enumerate(PR):
            y = [100 * g[m, b, p, q][kind]["heldout"] for m in M[1:]]; ax[i, j].bar(np.arange(4) + .2 * (k - 1.5), y, .18, color=c, edgecolor="#898781", linewidth=.3, label=lab); rows += [[b, p, m, q, kind, v, 100 * g[m, b, p, q][kind]["test"]] for m, v in zip(M[1:], y)]
        ax[i, j].set(title=f"{b} at {p}: {q}", ylim=(0, 103)); ax[i, j].set_xticks(range(4), M[1:]); ax[i, j].grid(axis="x", visible=False)
[q.set_ylabel("accuracy, held-out") for q in ax[:, 0]]; finish(fig, "fig5_fixed_aligned_pooled_refitted", rows, ax[0, 0])

g = {(x["model"], x["pref"], x["rep"], x["task"], x["noise"]): x for x in R["noise"]}; fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True, sharey=True); rows = [["encoder", "preference", "model", "factor", "noise", "heldout", "test"]]; NS = (0, .1, .2, .4, .8)
for i, (b, u, t) in enumerate(ENC):
    for j, (p, q) in enumerate(((u, t), (u, "shape"), ("R", "shape"))):
        for m in M:
            if (m, p, b, q, 0) in g:
                y = [g[m, p, b, q, s] for s in NS]; ax[i, j].plot(NS, [held(v) for v in y], color=COL[m], marker=MK[m], label=m); rows += [[b, p, m, q, s, held(v), 100 * v["test"]] for s, v in zip(NS, y)]
        ax[i, j].set(title=f"{b} at {p}: {q}", ylim=(0, 103))
[q.set_xlabel("noise, share of the norm") for q in ax[1]]; [q.set_ylabel("linear accuracy, held-out") for q in ax[:, 0]]; finish(fig, "fig6_noise", rows, ax[0, 0])

# hypothesis 3 of the protocol: advantage at 5 and 10 % labels per transform, paired over images
Y = {(x["model"], x["pref"], x["rep"], x["transform"], x["task"], x["frac"], x["subset"]): np.unpackbits(np.array(x["ok"], np.uint8))[:3200] for x in L if x["ok"]}; rng = np.random.default_rng(57); ok = lambda m, p, b, tr, t: np.mean([Y[m, p, b, tr, t, f, s] for f in (.05, .1) for s in range(5)], 0); out = ["| encoder, factor | representation | P (centroid) | A1 | 54E | 54E - A1 | 54E - P | 54E - A1, both at the centroid |", "|" + "---|" * 8]


def d(x, y):
    z = (x - y)[200:]; n = len(z); B = 100 * z[rng.integers(n, size=(2000, n))].mean(1); return f"{100 * z.mean():+.1f} ({np.quantile(B, .025):+.1f}, {np.quantile(B, .975):+.1f}) [{100 * (x - y)[:200].mean():+.1f}]"


for b, u, t in ENC:
    for tr in ("original", "standardised", "whitened"):
        x = {m: ok(m, "C" if m == "P" else u, b, tr, t) for m in ("P", "A1", "54E")}; out.append(f"| {b}, {t} | {tr} | " + " | ".join(f"{100 * v[200:].mean():.1f} [{100 * v[:200].mean():.1f}]" for v in x.values()) + f" | {d(x['54E'], x['A1'])} | {d(x['54E'], x['P'])} | {d(ok('54E', 'C', b, tr, t), ok('A1', 'C', b, tr, t))} |")
open(os.path.join(T, "advantage_by_transform.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
