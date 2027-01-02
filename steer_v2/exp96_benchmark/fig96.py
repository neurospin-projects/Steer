"""Exp96 figures 1-6, PDF and PNG.   python3 fig96.py"""
import json, os      # noqa: E401

import matplotlib; matplotlib.use("Agg")      # noqa: E402,E702
import matplotlib.pyplot as plt
import numpy as np

import tab96 as T

INK, MUT, GRID, BLUE, ORANGE, AQUA = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a"; SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef4fc", "#9fc4f0", "#2a78d6", "#123f78"])
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}); F = os.path.join(T.H, "figures"); os.makedirs(F, exist_ok=True)
G = np.array(T.vt["grid"]); XY = np.stack([G[:, 2] + .5 * G[:, 0], G[:, 0] * 3 ** .5 / 2], 1); DS = ("vtp", "vtf"); S = {d: T.vt["ds"][d]["steer"]["54E/all"] for d in DS}; TK, TN, VN = T.TK, T.TN, T.VN


def save(f, n): f.savefig(os.path.join(F, n + ".pdf"), bbox_inches="tight"); f.savefig(os.path.join(F, n + ".png"), dpi=170, bbox_inches="tight"); plt.close(f)      # noqa: E702


def tri(ax, v, best=(), v1=None, title="", size=95):
    ax.scatter(*XY.T, c=v, cmap=SEQ, s=size, edgecolors="white", linewidths=.7, zorder=2); ax.plot([0, 1, .5, 0], [0, 0, 3 ** .5 / 2, 0], color=GRID, lw=1, zorder=0)
    if v1 is not None: ax.scatter(*XY[v1], marker="s", s=size * 2.1, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=3)      # noqa: E701
    for b in best: ax.scatter(*XY[b], s=size * .21, color=ORANGE, edgecolors="white", linewidths=.6, zorder=4)      # noqa: E701
    for t, x, y, h in (("R", .5, 1.0, "center"), ("U1", -.09, -.1, "right"), ("U2", 1.09, -.1, "left")): ax.text(x, y, t, fontsize=6.5, color=MUT, ha=h, va="center")      # noqa: E701
    ax.set_title(title, fontsize=7.5, pad=5); ax.set_xlim(-.2, 1.2); ax.set_ylim(-.17, 1.07); ax.set_aspect("equal"); ax.axis("off"); ax.text(.5, -.3, f"{np.min(v):.1f} to {np.max(v):.1f}", fontsize=6.5, color=MUT, ha="center", va="center")


# 1. test landscape of each task, one model per configuration
f, ax = plt.subplots(2, 6, figsize=(10.5, 4.3), gridspec_kw=dict(hspace=.55, wspace=.1))
for r, d in enumerate(DS):
    for i, t in enumerate(TK): tri(ax[r, i], np.array(S[d]["test"])[:, i], v1=S[d]["v1"][i], title=TN[t] + (" (an input)" if d == "vtp" and t == "ee1" else ""))      # noqa: E701
    ax[r, 0].text(-.42, .45, VN[d], rotation=90, va="center", ha="center", fontsize=8.5)
f.text(.5, -.01, "Test score, mean of 3 seeds; each triangle has its own colour scale, range below it. Square: preference chosen on validation (V1 consensus)", ha="center", fontsize=7.5, color=MUT); save(f, "fig1_vt_landscapes")
# 2. seeds and consensus, image + proprioception
U = T.vt["ds"]["vtp"]["use"]; f, ax = plt.subplots(len(U), 4, figsize=(7, 8.6), gridspec_kw=dict(hspace=.5, wspace=.1)); V = np.array(S["vtp"]["validation_seeds"])
for r, i in enumerate(U):
    for s in range(3): tri(ax[r, s], V[s, :, i], best=[int(V[s, :, i].argmax())], title=f"Seed {42 + s}" if r == 0 else "", size=70)      # noqa: E701
    C = (V[:, :, i] - V[:, :, i].mean(1, keepdims=True)).mean(0) + V[:, :, i].mean(); tri(ax[r, 3], C, best=[int(v.argmax()) for v in V[:, :, i]], v1=S["vtp"]["v1"][i], title="Mean of seeds and consensus" if r == 0 else "", size=70); ax[r, 0].text(-.4, .45, f"{TN[TK[i]]}\nagreement {S['vtp']['rho'][i]:.2f}", rotation=90, va="center", ha="center", fontsize=7.5)
f.text(.5, .05, "Validation score, image + proprioception. Orange: best preference of a seed. Square: V1 consensus", ha="center", fontsize=7.5, color=MUT); save(f, "fig2_seeds_consensus")
# 3. benchmark comparison: STEER minus each method
M = T.EXT + ("SimCLR",); tasks = [("vtp", i) for i in U] + [("vtf", i) for i in T.vt["ds"]["vtf"]["use"]]; f, ax = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw=dict(width_ratios=[5, 6, 3], wspace=.12)); y = np.arange(len(M))
CMP = matplotlib.colors.LinearSegmentedColormap.from_list("d", [ORANGE, "#f4f3ef", BLUE]); af = T.af
blocks = [(VN["vtp"], [(TN[TK[i]], [(T.vt["ds"]["vtp"]["against"][f"{m}/all/own"]["mean"][i], T.vt["ds"]["vtp"]["against"][f"{m}/all/own"]["word"][i]) for m in M]) for i in U]), (VN["vtf"], [(TN[TK[i]], [(T.vt["ds"]["vtf"]["against"][f"{m}/all/own"]["mean"][i], T.vt["ds"]["vtf"]["against"][f"{m}/all/own"]["word"][i]) for m in M]) for i in range(6)]), ("Released probe", [(n, [(af[d]["against"][m]["mean"], af[d]["against"][m]["word"]) for m in M]) for d, n in (("mosi", "MOSI"), ("humor", "UR-FUNNY"), ("sarcasm", "MUsTARD"))])]
for a, (h, c) in zip(ax, blocks):
    Z = np.array([[v[0] for v in col] for _, col in c]).T; a.imshow(np.clip(Z, -8, 8), cmap=CMP, vmin=-8, vmax=8, aspect="auto"); a.set_title(h, fontsize=8.5); a.set_xticks(range(len(c)), [n.replace(", ", ",\n").replace("Next position", "Next\nposition") for n, _ in c], fontsize=6.8); a.tick_params(length=0); a.set_yticks(y, [T.NM[m] for m in M] if a is ax[0] else [""] * len(M))
    for j, (_, col) in enumerate(c):
        for i, (v, w) in enumerate(col): a.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7, fontweight="bold" if w[0] in "hl" else "normal", color="white" if abs(v) > 7 else INK)      # noqa: E701
    a.set_xticks(np.arange(-.5, len(c)), minor=True); a.set_yticks(np.arange(-.5, len(M)), minor=True); a.grid(which="minor", color="white", lw=2); a.tick_params(which="minor", length=0); [s.set_visible(False) for s in a.spines.values()]
f.text(.5, -.06, "STEER V2 minus each method, points. Blue: STEER higher; orange: STEER lower. Bold: supported after Holm correction and on all three seeds. Colours stop at 8 points", ha="center", fontsize=7.5, color=MUT); save(f, "fig3_comparison")
# 4. one common preference against one per task, both minus the centroid
f, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=False, gridspec_kw=dict(wspace=.45))
for a, b, h in zip(ax, ("all", "ten"), ("All labels", "10 % of the labels")):
    x = {k: np.array(v) for k, v in T.vt["ds"]["vtp"]["steer"][f"54E/{b}"]["score"].items()}; yy = np.arange(len(U)); a.axvline(0, color=MUT, lw=.8)
    for k, c, o, l in (("common", AQUA, .14, "one common preference"), ("own", BLUE, -.14, "one preference per task")):
        d = (x[k] - x["centroid"])[:, U]; a.scatter(d.mean(0), yy - o, s=38, color=c, zorder=3, label=l, edgecolors="white", linewidths=.7); [a.scatter(s_, yy - o, s=8, color=c, alpha=.55, zorder=2) for s_ in d]
    a.set_yticks(yy, [TN[TK[i]] for i in U]); a.invert_yaxis(); a.set_title(h, fontsize=8.5); a.set_xlabel("gain over the centroid, points"); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
hd = ax[0].get_legend_handles_labels(); f.legend(*hd, frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.12)); f.text(.5, -.14, "Image + proprioception. Large: mean of 3 seeds; small: each seed. Preferences chosen on the other two seeds", ha="center", fontsize=7.5, color=MUT); save(f, "fig4_common_or_per_task")
# 5. usefulness of each modality against the chosen preference
f, ax = plt.subplots(1, 2, figsize=(7.4, 3), sharey=True, gridspec_kw=dict(wspace=.08))
for a, n, h in zip(ax, ("raw", "SimCLR"), ("Input features", "SimCLR encoders")):
    m = T.vt["modality"][n]; a.axhline(0, color=GRID, lw=1); a.axvline(0, color=GRID, lw=1)
    for d, c, l in (("vtp", BLUE, VN["vtp"]), ("vtf", ORANGE, VN["vtf"])): q = [p for p in m["points"] if p[0] == d]; a.scatter([p[2] for p in q], [p[3] for p in q], s=34, color=c, edgecolors="white", linewidths=.7, label=l, zorder=3)      # noqa: E701
    a.set_title(f"{h}: rank correlation {m['rho']:.2f}, p = {m['p']:.2f}", fontsize=8.5); a.set_xlabel("image alone minus touch alone, points"); a.tick_params(length=0)
ax[0].set_ylabel("chosen $\\lambda_{U1} - \\lambda_{U2}$"); ax[1].legend(frameon=False, fontsize=7.5, loc="lower right"); save(f, "fig5_usefulness")
# 6. summary: span and seed agreement of every dataset and task
R = []
for s, n in (("tri", "TriFeature"), ("mm_general", "MM-IMDb")):
    x = json.load(open(os.path.join(T.E94, s + ".json")))["budgets"]["all"]["models"]["54E"]; R += [(n, t, np.mean(x["span"][i]), x["rho"][i], x["span_ci"][i], x["v1"][i]) for i, t in enumerate(("Shape", "Deformation", "Texture") if s == "tri" else ("Weighted F1", "Macro F1"))]
for d in DS: R += [(VN[d], TN[TK[i]], np.mean(np.array(S[d]["span"])[:, i]), S[d]["rho"][i], S[d]["span_ci"][i], S[d]["v1"][i]) for i in T.vt["ds"][d]["use"]]      # noqa: E701
R += [(n, n, np.mean(af[d]["steer"]["span"]), af[d]["steer"]["rho"], af[d]["steer"]["span_ci"], None) for d, n in (("mosi", "MOSI"), ("humor", "UR-FUNNY"), ("sarcasm", "MUsTARD"))]
f, ax = plt.subplots(1, 2, figsize=(8, 5), sharey=True, gridspec_kw=dict(wspace=.06, width_ratios=[1.5, 1])); y = np.arange(len(R)); lab = [t if g == t else f"{g}: {t}" for g, t, *_ in R]
for i, r in enumerate(R):
    ok = r[4][0] > 0 and r[3] >= .5; c = BLUE if ok else MUT; ax[0].plot(r[4], [i, i], color=c, lw=2, solid_capstyle="round"); ax[0].scatter(r[2], i, s=34, color=c, edgecolors="white", linewidths=.7, zorder=3); ax[1].scatter(r[3], i, s=34, color=c, edgecolors="white", linewidths=.7, zorder=3)
ax[0].set_yticks(y, lab, fontsize=7.5); ax[0].invert_yaxis(); ax[0].set_xscale("symlog", linthresh=10); ax[0].set_xticks([0, 2, 5, 10, 20, 50], ["0", "2", "5", "10", "20", "50"]); ax[0].set_xlabel("reproducible span, points (log scale above 10), 95 % interval"); ax[1].set_xlabel("agreement between seeds"); ax[1].axvline(.5, color=MUT, lw=.8, ls=(0, (3, 3))); ax[0].axvline(0, color=MUT, lw=.8); [a.grid(axis="x", color=GRID, lw=.8) or a.set_axisbelow(True) or a.tick_params(length=0) for a in ax]
f.text(.5, .01, "Blue: interval above 0 and agreement of at least 0.5. Grey: one of the two fails", ha="center", fontsize=7.5, color=MUT); save(f, "fig6_summary"); print("figures written")
