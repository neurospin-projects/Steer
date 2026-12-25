"""Exp69 figures from tables/json.   python3 fig69.py [1 2 … 9]"""
import json, os, sys      # noqa: E401

import matplotlib; matplotlib.use("Agg")      # noqa: E702
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import lib69 as K

J = {s: json.load(open(p)) for s in K.SRC if os.path.exists(p := os.path.join(K.H, "tables", "json", s.replace(":", "_") + ".json"))}; INK, MUT, GRID, BLUE, ORANGE, AQUA, LG = "#1f1f1e", "#6b6a64", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a", "#d8d7d1"; DIV = LinearSegmentedColormap.from_list("d", ["#b3261e", "#e58a84", "#efefef", "#7fa3dc", "#1c5cab"]); SEQ = LinearSegmentedColormap.from_list("s", ["#f7f9fc", "#a9c6ec", "#2a78d6", "#123f78"]); BU = {"few": ("few_labels", "5 and 10 % of the labels"), "all": ("all_labels", "all labels")}; MULTI = [s for s in ("tri", "mm", "own:mosei", "F:mosei", "C:mosei") if s in J]; ONE = [s for s in J if s not in MULTI]
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": LG, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "pdf.fonttype": 42}); XY = np.c_[K.PF[:, 2] + K.PF[:, 0] / 2, K.PF[:, 0] * np.sqrt(3) / 2]; NOTE = "Modality 1 = vision (M1, poster), modality 2 = text (M2, plot). Corners: R shared, U1 unique to modality 1, U2 unique to modality 2; grid step 0.25; middle point = centroid."; SH = dict(own="own", F="FactorCL", C="CoMM"); lab = lambda s: K.DS[s] if ":" not in s else f"{K.DS[s.split(':')[1]]} ({SH[s.split(':')[0]]})"; TN = {"Science Fiction": "sci-fi"}      # noqa: E731
WANT = set(sys.argv[1:]) or set("123456789"); HANDLES = [plt.Line2D([], [], color=INK, marker="x", ls="", label="best preference of the seed"), plt.Line2D([], [], color=INK, marker="o", mfc="none", ms=9, ls="", label="V1 consensus"), plt.Line2D([], [], color=INK, marker="D", mfc="none", ms=8, mew=.7, ls="", label="regional consensus (absent: none declared)")]


def save(f, n): [f.savefig(os.path.join(K.H, "figures", f"{n}.{e}"), dpi=160, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)      # noqa: E702


def tri(a, z, vm, s=62):
    a.axis("off"); a.set_aspect("equal"); a.set_xlim(-.2, 1.2); a.set_ylim(-.27, 1.1); a.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], color=LG, lw=.8, zorder=0); [a.text(x, y, t, ha="center", va=v, color=MUT, fontsize=6) for x, y, t, v in ((.5, .95, "R", "bottom"), (-.05, -.1, "U1", "top"), (1.05, -.1, "U2", "top"))]; return a.scatter(XY[:, 0], XY[:, 1], c=z, s=s, cmap=DIV, vmin=-vm, vmax=vm, linewidths=0, zorder=2)      # noqa: E702


def side(a, t, vm=None): a.text(-.34, .42, t.replace(" (", "\n("), rotation=90, va="center", ha="center", fontsize=7.2); vm is not None and a.text(1.24, .8, f"±{vm:.1f}", fontsize=6, color=MUT, ha="center")      # noqa: E702


def seedrow(A, s, b, t, name, m="54E", head=False):
    q = J[s][b][f"{m}|heads"]; D = np.array(q["sel"])[:, :, t]; D = D - D.mean(1, keepdims=True); vm = max(np.abs(D).max(), .5); a = q["agreement"]
    for i in range(4):
        z = D[i] if i < 3 else D.mean(0); h = tri(A[i], z / vm, 1); head and A[i].set_title(f"seed {K.S[i]}" if i < 3 else "mean + consensus", fontsize=7.5)
        if i < 3: A[i].scatter(*XY[a["best"][t][i]], marker="x", s=24, color=INK, lw=1.4, zorder=5)      # noqa: E701
        else:
            A[i].scatter(*XY[a["v1"][t]], s=135, facecolors="none", edgecolors=INK, lw=1.3, zorder=4)
            if a["state"][t] in ("exact", "neighbourhood", "region"): A[i].scatter(*XY[a["regional"][t]], s=165, marker="D", facecolors="none", edgecolors=INK, lw=.9, zorder=4)      # noqa: E701
    if name: side(A[0], name)      # noqa: E701
    A[3].text(1.13, .72, f"±{vm:.1f}", fontsize=6.2, color=MUT, ha="center"); return h


def fin(f, A, h, t, handles=True, l_="score against the mean of the 16 preferences, as a share of the range of the row (range printed on the right, in points)"):
    f.colorbar(h, ax=A, shrink=.4, aspect=30, location="right", label=l_); handles and f.legend(handles=HANDLES, loc="outside lower center", ncol=3, frameon=False); f.suptitle(t + "\n" + NOTE, fontsize=8)


if "1" in WANT:                                                      # 1 individual seeds and consensus
    for b, (tag, bl) in BU.items():
        for s in MULTI:
            T = J[s][b]["kept"]; n = len(T); c = 2 if n > 8 else 1; R = -(-n // c); f, A = plt.subplots(R, 4 * c, figsize=(6.6 * c + .6, 1.28 * R + 1.1), layout="constrained", squeeze=False)
            for t in range(R * c):
                g = A[t % R, 4 * (t // R):4 * (t // R) + 4]
                if t < n: h = seedrow(g, s, b, t, T[t], head=t % R == 0)      # noqa: E701
                else: [a.axis("off") for a in g]      # noqa: E701
            fin(f, A, h, f"{lab(s)}, 54E, four heads, {bl}: selection {K.METRIC(s)} of every seed", l_="share of the range of the row (points, printed right)")
            save(f, f"fig1_seeds_{s.replace(':', '_')}_{tag}")
    f, A = plt.subplots(len(ONE), 8, figsize=(13.4, 1.28 * len(ONE) + 1.1), layout="constrained")
    for i, s in enumerate(ONE):
        for k, b in enumerate(BU): h = seedrow(A[i, 4 * k:4 * k + 4], s, b, 0, lab(s) if k == 0 else "", head=i == 0)      # noqa: E701
    fin(f, A, h, "Single-task datasets, 54E, four heads: selection balanced accuracy of every seed. Left four columns: 5 and 10 % of the labels; right four: all labels", l_="share of the range of the row (points, printed right)"); save(f, "fig1_seeds_single_tasks")

if "2" in WANT:                                                      # 2 A1 against 54E, same scale within a task
    def pair(A, s, b, t, name, head):
        D = {m: np.array(J[s][b][f"{m}|heads"]["test"])[:, :, t].mean(0) for m in ("A1", "54E")}; r = D["A1"][K.CEN]; vm = max(max(np.abs(v - r).max() for v in D.values()), .5)
        for a, (m, v) in zip(A, D.items()): h = tri(a, (v - r) / vm, 1); a.scatter(*XY[J[s][b][f"{m}|heads"]["agreement"]["v1"][t]], s=135, facecolors="none", edgecolors=INK, lw=1.3, zorder=4); head and a.set_title(m, fontsize=8)      # noqa: E701,E702
        side(A[0], name); A[1].text(1.13, .72, f"±{vm:.1f}", fontsize=6.2, color=MUT, ha="center"); return h
    L2 = "test, against A1 centroid\n(share of the range printed right)"
    for g, items in dict(tri=[("tri", t) for t in range(3)], mm=[("mm", t) for t in range(23)], mosei=[(s, t) for t in range(7) for s in MULTI if "mosei" in s], single=[(s, 0) for s in ONE]).items():
        for b, (tag, bl) in BU.items():
            I = [(s, t) for s, t in items if t < len(J[s][b]["kept"])]; c = dict(tri=3, mm=5, mosei=3, single=5)[g]; R = -(-len(I) // c); f, A = plt.subplots(R, 2 * c, figsize=(3.3 * c + .8, 1.45 * R + 1.1), layout="constrained", squeeze=False); [a.axis("off") for a in A.ravel()]
            for i, (s, t) in enumerate(I): h = pair(A[i // c, 2 * (i % c):2 * (i % c) + 2], s, b, t, J[s][b]["kept"][t] + (f" ({SH[s.split(':')[0]]})" if g == "mosei" else "") if g != "single" else lab(s), i < c)      # noqa: E701
            fin(f, A, h, f"{dict(tri='TriFeature', mm='MM-IMDb', mosei='MOSEI multitask, three pipelines', single='Single-task datasets')[g]}, four heads, {bl}: A1 and 54E on test, mean of three seeds. Circle: V1 consensus", False, L2); save(f, f"fig2_A1_54E_{g}_{tag}")

ORD = [s for s in K.SRC if s in J][::-1]; Y = np.arange(len(ORD)); COL = {"A1": ORANGE, "54E": BLUE}; OFF = {"A1": .17, "54E": -.17}


def rows(a, first, zero=True): a.set_yticks(Y, [lab(s) for s in ORD]); a.tick_params(axis="y", length=0, labelleft=first); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.set_ylim(-.6, len(ORD) - .4); zero and a.axvline(0, color=MUT, lw=.8)      # noqa: E702
def dots(a, x, y, v, c, mk="o"): a.plot([min(v), max(v)], [y, y], color=c, lw=1.6, alpha=.45, solid_capstyle="round"); a.scatter([np.mean(v)], [y], color=c, s=30, marker=mk, zorder=3, edgecolors="white", linewidths=.6)      # noqa: E702


LEG = [plt.Line2D([], [], color=COL[m], marker="o", lw=1.6, label=f"{m} (mean, range of the three seeds)") for m in COL]
if "3" in WANT:                                                      # 3 stability
    f, A = plt.subplots(1, 4, figsize=(12.5, 5.4), layout="constrained", sharey=True)
    for i, (b, (_, bl)) in enumerate(BU.items()):
        for s, y in zip(ORD, Y):
            for m in COL:
                a = J[s][b][f"{m}|heads"]["agreement"]; A[i].scatter(np.mean(a["rho"]), y + OFF[m], color=COL[m], s=34, zorder=3); A[i].scatter(a["null"]["rho"], y + OFF[m], color=COL[m], marker="|", s=60, zorder=2); A[2 + i].scatter(np.mean(a["distance"]), y + OFF[m], color=COL[m], s=34, zorder=3); A[2 + i].scatter(a["null"]["distance"], y + OFF[m], color=COL[m], marker="|", s=60)
        A[i].axvline(.5, color=MUT, ls="--", lw=.9); A[i].set_title(f"Rank correlation between seeds\n{bl}", fontsize=8.5); A[i].set_xlim(-.45, 1); A[2 + i].set_title(f"Distance between the picks of the seeds\n{bl}", fontsize=8.5); A[2 + i].set_xlim(-.05, 1.05)
    [rows(a, i == 0, i < 2) for i, a in enumerate(A)]; f.legend(handles=[plt.Line2D([], [], color=COL[m], marker="o", ls="", label=m) for m in COL] + [plt.Line2D([], [], color=INK, marker="|", ls="", ms=8, label="chance: simplex turned or mirrored"), plt.Line2D([], [], color=MUT, ls="--", label="threshold 0.5")], loc="outside lower center", ncol=4, frameon=False); f.suptitle("Do the seeds agree? Four heads, mean over tasks (distance: 0 = same preference, 1 = opposite corners)", fontsize=9); save(f, "fig3_stability")
if "4" in WANT:                                                      # 4 performance against reproducible span
    f, A = plt.subplots(1, 6, figsize=(15, 5.4), layout="constrained", sharey=True)
    for i, (b, (_, bl)) in enumerate(BU.items()):
        for s, y in zip(ORD, Y):
            q = J[s][b]
            for m in COL:
                p = q[f"{m}|heads"]["policy"]; d = q.get(f"diff|{m}|v1 - baseline"); d and dots(A[3 * i], 0, y + OFF[m], np.clip(d["seeds"], -13, None), COL[m]); dots(A[3 * i + 1], 0, y + OFF[m], q[f"diff|{m}|v1 - P"]["seeds"], COL[m]); dots(A[3 * i + 2], 0, y + OFF[m], (np.array(p["hi"]) - np.array(p["lo"])).mean(1), COL[m])
        for k, t in enumerate(("Selected - best\nlabel-free baseline", "Selected - P\n(same heads)", "Reproducible span")): A[3 * i + k].set_title(f"{t}\n{bl}", fontsize=8)      # noqa: E701
        A[3 * i + 2].set_xscale("symlog", linthresh=6); A[3 * i + 2].set_xticks([-5, 0, 5, 30], ["-5", "0", "5", "30"])
    [rows(a, i == 0) for i, a in enumerate(A)]; f.legend(handles=LEG, loc="outside lower center", ncol=2, frameon=False); f.suptitle("Performance and span, four heads, points of the main metric (accuracy, AP, balanced accuracy). Preference chosen on two seeds, scored on the third. Span axis: linear to 6, then logarithmic", fontsize=9); save(f, "fig4_performance_and_span")
if "5" in WANT:                                                      # 5 label efficiency
    f, A = plt.subplots(3, 5, figsize=(14, 8), layout="constrained"); X = range(4); BB = ("5 %", "10 %", "25 %", "all"); ST = {"SimCLR": ("#8a8983", "-", "s"), "CoMM": (AQUA, "-", "^"), "FactorCL": ("#a35bc4", "-", "v"), "CLIP": ("#c9a227", "-", "D")}; seen = {}
    for a, s in zip(A.ravel(), [s for s in K.SRC if s in J]):
        def ln(v, n, **k):
            if all(x is not None for x in v): seen[n] = a.plot(X, v, label=n, **k)[0]      # noqa: E701
        for m in K.baselines(s): n = dict(comm="CoMM", factorcl="FactorCL").get(m, m); c, ls, mk = ST[n]; ln([next((np.mean(v["test"]) for k, v in J[s][b].items() if k.startswith(m + "|") and "reference" not in v), None) for b in BB], n, color=c, ls=ls, marker=mk, ms=4, lw=1.2)      # noqa: E701,E702
        ln([np.mean(J[s][b]["P|heads"]["test"]) if "P|heads" in J[s][b] else None for b in BB], "P, heads", color=INK, marker="o", ms=4, lw=1.4)
        for m in COL: v = {h: [np.mean(J[s][b][f"{m}|heads"]["policy"][h]) for b in BB] for h in ("centroid", "v1")}; ln(v["centroid"], f"{m}, centroid", color=COL[m], ls="--", lw=1.2); ln(v["v1"], f"{m}, selected", color=COL[m], marker="o", ms=5, lw=2)      # noqa: E701,E702
        a.set_xticks(X, ["5 %", "10 %", "25 %", "100 %"]); a.set_title(lab(s), fontsize=8.5); a.set_ylabel(K.METRIC(s)); a.grid(axis="y", color=GRID)
    [a.axis("off") for a in A.ravel()[len(J):]]; f.legend(handles=list(seen.values()), loc="outside lower center", ncol=9, frameon=False); f.suptitle("Label efficiency. Four heads for P, A1 and 54E (one preference per task, chosen on two seeds, scored on the third); own output for the baselines. Mean of three seeds", fontsize=9); save(f, "fig5_label_efficiency")
if "6" in WANT:                                                      # 6 selected, centroid, global
    CP = (("v1 - centroid", "Per task - centroid"), ("global - centroid", "Common preference - centroid"), ("v1 - global", "Per task - common preference")); f, A = plt.subplots(2, 3, figsize=(12.5, 9.6), layout="constrained", sharey=True)
    for i, (b, (_, bl)) in enumerate(BU.items()):
        for k, (c, t) in enumerate(CP):
            for s, y in zip(ORD, Y):
                for m in COL:
                    d = J[s][b].get(f"diff|{m}|{c}")
                    if d is None or len(J[s][b]["kept"]) < 2 and "global" in c: continue      # noqa: E701
                    A[i, k].plot([d["lo"], d["hi"]], [y + OFF[m]] * 2, color=COL[m], lw=1.8, alpha=.5); A[i, k].scatter(d["mean"], y + OFF[m], color=COL[m], s=30, zorder=3); A[i, k].scatter(d["seeds"], [y + OFF[m]] * 3, color=COL[m], s=9, marker="|", zorder=4)
            rows(A[i, k], k == 0); A[i, k].set_title(f"{t}, {bl}", fontsize=8.5)
    f.legend(handles=[plt.Line2D([], [], color=COL[m], marker="o", lw=1.8, label=f"{m}: mean, 95 % interval") for m in COL] + [plt.Line2D([], [], color=INK, marker="|", ls="", label="single seeds")], loc="outside lower center", ncol=3, frameon=False); f.suptitle("What choosing a preference brings, four heads, points of the main metric (single-task datasets: first column only)", fontsize=9); save(f, "fig6_selected_centroid_global")
if "7" in WANT:                                                      # 7 before and after removing the common effect
    for b, (tag, bl) in BU.items():
        for s in MULTI:
            T = J[s][b]["kept"]; n = len(T); V = np.array(J[s][b]["54E|heads"]["sel"]); I, c = K.dc(V); D = [(V - V.mean(1, keepdims=True)).mean(0), I.mean(0)]; per = min(n, 8); B_ = -(-n // per); f, A = plt.subplots(2 * B_, per, figsize=(1.55 * per + 1, 3.25 * B_ + 1), layout="constrained", squeeze=False); [a.axis("off") for a in A.ravel()]; vm = [np.percentile(np.abs(x), 98) for x in D]
            for t in range(n):
                for k in (0, 1): a = A[2 * (t // per) + k, t % per]; h = tri(a, D[k][:, t] / vm[k], 1, 56); k == 0 and a.set_title(T[t], fontsize=7.6); t % per == 0 and side(a, ("before", "after")[k])      # noqa: E701,E702
            q = J[s][b]["54E|heads"]["interaction"]; fin(f, A, h, f"{lab(s)}, 54E, four heads, {bl}, selection scores, mean of the seeds. Before (task mean removed, scale ±{vm[0]:.1f} points) and after removing the common preference effect (±{vm[1]:.1f})\nReproducible size: common {q['common']:.2f}, task-specific {q['interaction']:.2f}; correlation of the task-specific part between seeds {q['correlation']:+.2f}, p = {q['p']:.3f}", False, "share of the scale of the row"); save(f, f"fig7_interaction_{s.replace(':', '_')}_{tag}")
if "8" in WANT and "tri" in J:                                       # 8 heads on TriFeature
    O = json.load(open(os.path.join(K.H, "tables", "json", "_heads.json")))["tri"]; REP = ("r1", "r2", "u1", "u2", "shared", "unique", "heads", "enc"); PV = ("centroid", "R", "U1", "U2")
    for b, (tag, bl) in BU.items():
        f, A = plt.subplots(1, 9, figsize=(15.5, 4.1), layout="constrained", gridspec_kw=dict(width_ratios=[1] * 9)); k = 0
        for m in ("P", "A1", "54E"):
            for p in range(1 if m == "P" else 4):
                M = np.array([O[f"{m}|{b}"][r][p] for r in REP]); a = A[k]; h = a.imshow(M, cmap=SEQ, vmin=10, vmax=100, aspect="auto"); [a.text(x, y, f"{M[y, x]:.0f}", ha="center", va="center", fontsize=7, color="white" if M[y, x] > 62 else INK) for y in range(len(REP)) for x in range(3)]; a.set_xticks(range(3), ["shape", "deform.", "texture"], rotation=40, ha="right"); a.set_yticks(range(len(REP)), [K.REPN[r] for r in REP] if k == 0 else []); a.tick_params(length=0); a.set_title(f"{m}\n{PV[p]}", fontsize=8.5); [q.set_visible(False) for q in a.spines.values()]; k += 1
        f.colorbar(h, ax=A, shrink=.8, label="accuracy (%), chance 10"); f.suptitle(f"TriFeature: what each head exposes (linear probe, {bl}, mean of three seeds, 3,000 held-out images). Intended: r1, r2 shape; u1 deformation; u2 texture", fontsize=9); save(f, f"fig8_heads_{tag}")
if "9" in WANT:                                                      # 9 summary
    import re
    L = [r.strip("| \n").split(" | ") for r in open(os.path.join(K.H, "tables", "exp69_verdicts.md")) if r.startswith("|") and not r.startswith("|---")][1:]; CO = {"yes": "#cfe8d8", "partly": "#fbe9c4", "partial": "#fbe9c4", "no": "#f6d3cf", "not": "#eeede8"}; f, A = plt.subplots(1, 2, figsize=(17, 7.4), layout="constrained")
    for a, m in zip(A, ("54E", "A1")):
        R = [r for r in L if r[1] == m]; a.set_xlim(0, 5.55); a.set_ylim(len(R), -1); a.axis("off"); a.set_title(m, fontsize=11, loc="left"); [a.text(1.5 + 1.0 * i, -.35, t, ha="center", va="center", fontsize=7.8, weight="bold") for i, t in enumerate(("Competitive", "Reproducible\nspan", "Stable\npreferences", "Task-specific\nbenefit"))]
        for y, r in enumerate(R):
            a.text(0, y + .5, r[0].replace(", ", "\n", 1), va="center", fontsize=7.4)
            for i, c in enumerate(r[2:6]):
                v, _, num = c.partition(": "); nums = re.findall(r"[+-]\d+\.\d|ρ [-\d.]+ / [-\d.]+", num); short = {0: f"{' / '.join(nums[:2])} vs best", 1: " / ".join(nums[:2]) + (", " + num.split(", ")[1] if ", " in num else ""), 2: nums[0] if nums else "", 3: " / ".join(nums[:2])}[i]; a.add_patch(plt.Rectangle((1.02 + i, y + .05), .96, .9, color=CO[v.split()[0].strip(":")])); a.text(1.5 + i, y + .33, v, ha="center", va="center", fontsize=7.2, weight="bold"); a.text(1.5 + i, y + .7, short, ha="center", va="center", fontsize=6.4, color=INK)
    f.suptitle("Exp69 verdicts, four heads (numbers: 5-10 % of the labels / all labels, points). Rules fixed before the analysis. Head specialization can only be verified on TriFeature", fontsize=9.5); save(f, "fig9_summary")
print("figures", sorted(WANT))
