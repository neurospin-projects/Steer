"""Figures for the paper from tables/json/criteria (second protocol).   python3 fig_paper69.py [F1 F2 ...]
Landscapes: large dots = the 16 evaluated preferences, coloured by the measured test score; the pale surface between them is a linear interpolation, for reading only. Same colour range for all panels of a task, never narrower than 5 points."""
import json
import os
import sys

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import matplotlib.tri as mt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import lib69 as K

D = os.path.join(K.H, "tables", "json", "criteria"); J = {f[:-5].replace("_", ":", 1): json.load(open(os.path.join(D, f))) for f in os.listdir(D)}; INK, MUT, GRID, BLUE, ORANGE, AQUA, LG = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a", "#c9c8c1"; CM = LinearSegmentedColormap.from_list("s", ["#eef4fb", "#8db8e8", "#2a78d6", "#123f78"]); XY = np.array([[p[2] + p[1] * .5 if False else p[1] * 0 + p[2] * 1 + p[0] * .5, p[0] * np.sqrt(3) / 2] for p in K.PF])      # U1 left, U2 right, R top
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": LG, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}); BN = dict(few="5-10 % of the labels", all="all labels"); WANT = set(sys.argv[1:]); on = lambda k: not WANT or k in WANT; M = np.mean      # noqa: E731
SHORT = {"non-neutral sentiment": "sentiment, no neutral", "weighted F1, 23 genres": "23 genres, weighted F1", "macro F1, 23 genres": "23 genres, macro F1", "mean over genres": "mean of genres, AP", "macro F1, mean of genres": "mean of genres, macro F1", "digit": "digit"}; UNIT = lambda s: "AP" if s == "mm" else "F1" if s == "mm:general" else "F1" if s == "mm:f1" else "accuracy" if s in ("tri", "av") else "balanced accuracy"      # noqa: E731


def save(f, n): [f.savefig(os.path.join(K.H, "figures", f"paper_{n}.{e}"), dpi=180, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f); print(n, flush=True)      # noqa: E702


def simplex(a, corners=True):
    a.axis("off"); a.set_aspect("equal"); a.set_xlim(-.19, 1.19); a.set_ylim(-.17, 1.06); a.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color=LG, lw=.8, zorder=0)
    if corners: [a.text(x, y, t, ha="center", va="center", color=MUT, fontsize=8) for x, y, t in ((-.1, -.02, "U1"), (1.1, -.02, "U2"), (.5, .99, "R"))]      # noqa: E701


def land(a, z, lo, hi, numbers=False):
    simplex(a); g = mt.Triangulation(*XY.T); a.tricontourf(g, z, levels=np.linspace(lo, hi, 25), cmap=CM, alpha=.38, extend="both", zorder=1); h = a.scatter(*XY.T, c=z, cmap=CM, vmin=lo, vmax=hi, s=88, edgecolors="white", linewidths=1.1, zorder=3)
    if numbers: [a.text(x, y - .085, format(v, numbers if isinstance(numbers, str) else ".0f"), ha="center", va="center", fontsize=5.8, color=INK, zorder=5) for (x, y), v in zip(XY, z)]      # noqa: E701
    return h


HND = [Line2D([], [], marker="x", color=ORANGE, ls="", mew=2, ms=7, label="chosen on the validation scores of the seed"), Line2D([], [], marker="o", mfc="none", mec=ORANGE, mew=2, ls="", ms=11, label="V1 consensus of the three seeds"), Line2D([], [], marker="s", mfc="none", mec=INK, mew=1.2, ls="", ms=12, label="regional consensus (absent if the seeds do not agree)"), Line2D([], [], marker="o", color=BLUE, mec="white", ls="", ms=8, label="evaluated preference (measured test score)"), Patch(color=BLUE, alpha=.3, label="interpolation between the points")]


def landscapes(name, items, b, title, model="54E"):
    items = [(s, t) for s, t in items if s in J and b in J[s]["budgets"]]
    if not items: return      # noqa: E701
    f, A = plt.subplots(len(items), 4, figsize=(10.4, 2.35 * len(items) + .9), layout="constrained", squeeze=False)
    for r, (s, n) in zip(A, items):
        t = J[s]["tasks"].index(n); z = J[s]["budgets"][b]["models"][model]; T = np.array(z["test"])[:, :, t]; m = T.mean(0); lo, hi = min(T.min(), m.min()), max(T.max(), m.max()); w = max(5 - (hi - lo), 0) / 2; lo, hi = lo - w, hi + w
        for j in range(3): h = land(r[j], T[j], lo, hi, True); r[j].scatter(*XY[z["best"][t][j]], marker="x", s=70, color=ORANGE, lw=2.2, zorder=6)      # noqa: E701,E702
        land(r[3], m, lo, hi, True); r[3].scatter(*XY[z["v1"][t]], s=210, facecolors="none", edgecolors=ORANGE, lw=2.2, zorder=6); c = f.colorbar(h, ax=r, shrink=.8, aspect=16, pad=.01); c.outline.set_visible(False); c.ax.tick_params(labelsize=7, length=0); c.set_label(f"test {UNIT(s)}", fontsize=7.5)
        if z["state"][t] in ("exact", "neighbourhood", "region"): r[3].scatter(*XY[z["regional"][t]], marker="s", s=330, facecolors="none", edgecolors=INK, lw=1.3, ls=(0, (3, 2)), zorder=6)      # noqa: E701
        g_ = [(k, z["against"][k]["mean"][t]) for k in ("FactorCL", "CoMM") if k in z["against"]]; r[3].text(-.02, .9, "against\n" + "\n".join(f"{k} {v:+.1f}" for k, v in g_), fontsize=7, color=MUT, ha="center", va="top")
        r[0].text(-.3, .43, (SHORT.get(n, n)[0].upper() + SHORT.get(n, n)[1:]) + ({"own": ", own pipeline", "C": ", CoMM pipeline"}.get(s.split(":")[0], "") if len({x for x, y in items if y == n}) > 1 else ""), rotation=90, ha="center", va="center", fontsize=10, fontweight="bold"); fl = z["state"][t]; r[3].text(1.0, .9, f"rank corr. {z['rho'][t]:.2f}" + ("\nflat landscape" if fl == "flat" else "\nseeds disagree" if fl == "disagreement" else ""), fontsize=7, color=MUT, ha="center", va="top")
    [a.set_title(x, fontsize=9.5) for a, x in zip(A[0], ("Seed 42", "Seed 43", "Seed 44", "Mean of the seeds"))]; f.legend(handles=HND, loc="outside lower center", ncol=2, frameon=False, fontsize=8); f.suptitle(f"{title}, {BN[b]}", fontsize=10.5); save(f, name + "_" + b)


for b in ("few", "all"):
    if on("F1"): landscapes("F1_trifeature_landscapes", [("tri", t) for t in ("shape", "deformation", "texture")], b, "TriFeature: 54E, four heads")      # noqa: E701
    if on("F2"): landscapes("F2_mmimdb_landscapes", [("mm", t) for t in ("animation", "documentary", "music")], b, "MM-IMDb: 54E, four heads")      # noqa: E701
    if on("F3"): landscapes("F3_mosei_landscapes", [("C:mosei", t) for t in ("happy", "sad", "disgust")], b, "MOSEI, CoMM pipeline: 54E, four heads"); [landscapes(f"A_F3_mosei_{p}_landscapes", [(f"{p}:mosei", t) for t in ("happy", "sad", "disgust")], b, f"MOSEI, {K.PIPE[p]}: 54E, four heads") for p in ("own", "F")]      # noqa: E701,E702
    if on("F4"): landscapes("F4_general_benchmarks", [("mm:general", "weighted F1, 23 genres") if b == "all" else ("mm", "mean over genres"), ("C:nn", "non-neutral sentiment"), ("av", "digit")], b, "Main benchmarks (MM-IMDb, MOSEI, AV-MNIST): 54E, four heads")      # noqa: E701
    if on("F8"):
        landscapes("F8_mosei_own_pipeline", [("own:mosei", t) for t in ("happy", "sad", "anger", "disgust", "fear")] + [("own:nn", "non-neutral sentiment")], b, "MOSEI, own pipeline: 54E, four heads"); landscapes("F8_mosei_comm_pipeline", [("C:mosei", t) for t in ("happy", "sad", "anger", "disgust", "fear")] + [("C:nn", "non-neutral sentiment")], b, "MOSEI, CoMM pipeline: 54E, four heads"); landscapes("F8_urfunny_mmimdb", [("own:humor", "humor"), ("C:humor", "humor"), ("mm:general", "weighted F1, 23 genres"), ("mm:general", "macro F1, 23 genres"), ("mm", "mean over genres")], b, "UR-FUNNY (own, then CoMM pipeline) and MM-IMDb: 54E, four heads")      # noqa: E701,E702
    if on("A1"):
        for s in ("mm", "own:mosei", "F:mosei", "C:mosei"):
            if s in J: T = [J[s]["tasks"][i] for i in J[s]["budgets"][b]["kept"]]; [landscapes(f"A_all_tasks_{s.replace(':', '_')}_{i // 6 + 1}", [(s, t) for t in T[i:i + 6]], b, f"{J[s]['title']}: 54E, four heads") for i in range(0, len(T), 6)]      # noqa: E701,E702

GEN = [("tri", "shape"), ("tri", "deformation"), ("tri", "texture"), ("mm", "animation"), ("mm", "documentary"), ("mm", "music"), ("C:mosei", "happy"), ("C:mosei", "sad"), ("C:mosei", "disgust"), ("mm:general", "weighted F1, 23 genres"), ("C:nn", "non-neutral sentiment"), ("av", "digit")]
if on("F5"):                                                         # picks of the seeds and the region acceptable in at least two seeds
    for b in ("few", "all"):
        G = [(s, t) for s, t in GEN if s in J and b in J[s]["budgets"]]; c = 6 if len(G) > 9 else 3; R = -(-len(G) // c); f, A = plt.subplots(R, c, figsize=(2.15 * c, 2.25 * R + .7), layout="constrained", squeeze=False); [a.axis("off") for a in A.flat]
        for a, (s, n) in zip(A.flat, G):
            t = J[s]["tasks"].index(n); z = J[s]["budgets"][b]["models"]["54E"]; V = np.array(z["sel"])[:, :, t]; tau = V.std(0, ddof=1).mean(); ok = (V.max(1, keepdims=True) - V <= tau + 1e-12).sum(0) >= 2; simplex(a); a.scatter(*XY.T, s=16, color=LG, zorder=1); a.scatter(*XY[ok].T, s=190, color=BLUE, alpha=.22, lw=0, zorder=2); a.scatter(*XY[z["v1"][t]], s=250, facecolors="none", edgecolors=ORANGE, lw=1.8, zorder=3)
            for i, (mk, p) in enumerate(zip("^so", z["best"][t])): a.scatter(*(XY[p] + np.array([(-.045, 0), (.045, 0), (0, .06)])[i]), marker=mk, s=34, color=INK, zorder=4)      # noqa: E701
            a.set_title(f"{K.DS['mm' if s[:2] == 'mm' else 'mosei' if ':' in s else s].replace(' multitask', '') if s != 'av' else 'AV-MNIST'}: {SHORT.get(n, n)}\nrank corr. {z['rho'][t]:.2f}{', flat' if z['state'][t] == 'flat' else ''}", fontsize=7.6)
        f.legend(handles=[*[Line2D([], [], marker=m, color=INK, ls="", label=f"seed {d}") for m, d in zip("^so", K.S)], Line2D([], [], marker="o", mfc="none", mec=ORANGE, mew=1.8, ls="", ms=11, label="V1 consensus"), Patch(color=BLUE, alpha=.25, label="acceptable in at least two seeds")], loc="outside lower center", ncol=5, frameon=False, fontsize=8); f.suptitle(f"Preferences chosen on validation scores, 54E, four heads, {BN[b]}", fontsize=10); save(f, "F5_preference_reproducibility_" + b)

ROW = [("tri", None), ("mm:general", "weighted F1, 23 genres"), ("mm:general", "macro F1, 23 genres"), ("mm:f1", "macro F1, mean of genres"), ("mm", "mean over genres"), ("own:nn", "non-neutral sentiment"), ("F:nn", "non-neutral sentiment"), ("C:nn", "non-neutral sentiment"), ("av", "digit"), ("own:humor", "humor"), ("C:humor", "humor")]; BL = ("P", "SimCLR", "CLIP-style", "FactorCL", "CoMM", "input features")
if on("F6"):                                                         # 54E selected minus every baseline, 95 % interval; TriFeature on its own scale
    for b in ("few", "all"):
        G = [(s, t) for s, t in ROW if s in J and b in J[s]["budgets"]]; tri = [g for g in G if g[0] == "tri"]; rl = [g for g in G if g[0] != "tri"]; f, AA = plt.subplots(2, len(BL), figsize=(12.6, .4 * len(G) + 2.3), sharey="row", sharex="row", layout="constrained", gridspec_kw=dict(height_ratios=[1.1, len(rl)]))
        for A, GG in zip(AA, (tri, rl)):
            for y, (s, n) in enumerate(GG):
                q = J[s]["budgets"][b]["models"]["54E"]; t = None if n is None else J[s]["tasks"].index(n)
                for a, k in zip(A, BL):
                    d = q["mean_own"]["against"].get(k) if n is None else None if k not in q["against"] else dict(seeds=q["against"][k]["seeds"][t], interval=q["against"][k]["interval"][t])
                    if d is None: a.text(.03, y, "not run", fontsize=6.5, color=MUT, ha="left", va="center", transform=a.get_yaxis_transform()); continue      # noqa: E701,E702
                    m, (lo, hi) = M(d["seeds"]), d["interval"]; c = BLUE if lo > 0 and min(d["seeds"]) > 0 else ORANGE if hi < 0 and max(d["seeds"]) < 0 else MUT; a.plot([lo, hi], [y, y], color=c, lw=2.4, solid_capstyle="round"); a.scatter(d["seeds"], [y + .27] * len(d["seeds"]), s=7, color=c, alpha=.6, lw=0); a.scatter(m, y, s=30, color=c, zorder=3)
            for a in A: a.axvline(0, color=INK, lw=.8); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.tick_params(length=0, labelsize=8)      # noqa: E701,E702
            A[0].set_yticks(range(len(GG)), [("TriFeature, mean of 3 factors" if n is None else "AV-MNIST, digit" if s == "av" else ("MM-IMDb, " if s[:2] == "mm" else "") + (SHORT.get(n, n) if s[:2] == "mm" else f"{'UR-FUNNY' if 'humor' in s else 'MOSEI, no neutral'}, {dict(own='own', F='FactorCL', C='CoMM')[s.split(':')[0]]} pipeline")) for s, n in GG], fontsize=8.5); A[0].set_ylim(len(GG) - .4, -.6)
        AA[0][0].set_xlim(-3, 36); [a.set_title({"P": "P (plain, no steering)"}.get(k, k), fontsize=9) for a, k in zip(AA[0], BL)]
        f.legend(handles=[Line2D([], [], marker="o", color=c, lw=2, label=l_) for c, l_ in ((BLUE, "54E better: interval above 0 and all seeds"), (MUT, "inconclusive"), (ORANGE, "54E worse: interval below 0 and all seeds"))], loc="outside lower center", ncol=3, frameon=False, fontsize=8); f.suptitle(f"54E at the selected preference minus each baseline, points, {BN[b]} (bar: 95 % interval, small dots: seeds)", fontsize=10); save(f, "F6_against_baselines_" + b)

if on("F7"):                                                         # label efficiency
    G = [(s, n) for s, n in (("tri", "TriFeature, mean of 3 factors"), ("mm", "MM-IMDb, mean AP of the genres"), ("own:nn", "MOSEI, no neutral, own pipeline"), ("C:nn", "MOSEI, no neutral, CoMM pipeline"), ("av", "AV-MNIST, digit")) if s in J]; f, A = plt.subplots(1, len(G), figsize=(3.1 * len(G), 3.1), layout="constrained"); BU = ("5 %", "10 %", "25 %", "all"); COL = {"54E": BLUE, "P": INK, "SimCLR": ORANGE, "CoMM": AQUA, "FactorCL": "#8a63c9", "input features": MUT}
    if "av" in J: import criteria69 as CR; av = CR.AV("av")      # noqa: E701,E702
    for a, (s, n) in zip(A, G):
        for lab, c in COL.items():
            m = {"input features": "raw"}.get(lab, lab) if s != "mm" else {"CoMM": "comm", "FactorCL": "factorcl", "input features": "raw"}.get(lab, lab); x, y, e = [], [], []; kb = "few"      # genres scored with 5 % at every budget
            rep = "heads" if lab in ("54E",) else (J[s]["budgets"]["all"]["baselines"].get(lab) or {}).get("rep")
            if rep is None: continue      # noqa: E701
            for i, bu in enumerate(BU):
                q = av.L(m, rep, bu) if s == "av" else K.L(s, m, rep, bu)
                if q is None: continue      # noqa: E701
                V, T = (v[..., K.keep(s, kb)] if s != "av" else v for v in q); P = [K.v1(V[[k for k in range(len(V)) if k != j]]) for j in range(len(V))] if lab == "54E" and len(V) == 3 else np.zeros((len(V), V.shape[2]), int); v = np.array([T[j, P[j], np.arange(T.shape[2])].mean() for j in range(len(T))]); x.append(i); y.append(v.mean()); e.append((v.min(), v.max()))
            if x: a.plot(x, y, color=c, lw=2.4 if lab == "54E" else 1.4, marker="o", ms=5 if lab == "54E" else 3.5, label="54E, selected" if lab == "54E" else {"P": "P (plain, no steering)"}.get(lab, lab), zorder=4 if lab == "54E" else 3); a.fill_between(x, *np.array(e).T, color=c, alpha=.1, lw=0)      # noqa: E701,E702
        a.set_xticks(range(4), ["5", "10", "25", "100"]); a.set_title(n, fontsize=9); a.set_xlabel("labels, %"); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
    A[0].set_ylabel("test score"); h = {l_: q for a in A for q, l_ in zip(*a.get_legend_handles_labels())}; f.legend(h.values(), h.keys(), loc="outside lower center", ncol=6, frameon=False, fontsize=8); f.suptitle("Label efficiency: 54E at the preference chosen on the two other seeds (bands: lowest and highest seed)", fontsize=10); save(f, "F7_label_efficiency")
