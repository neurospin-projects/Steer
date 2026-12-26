"""Figures of Exp78 from tables/json (cons78.py) and icml_outputs/exp78/rank. A model that is not evaluated yet is left out.   python3 fig78.py [L S E R H G]
Landscapes: dots = evaluated preferences with their measured test score (mean of the seeds); pale surface = linear interpolation, for reading only; one colour range per row."""
import glob, json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); WANT = set(sys.argv[1:]); sys.argv = ["fig78", "none"]; sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads"))
import fig_paper69 as G      # noqa: E402
import lib69 as K      # noqa: E402

plt, Line2D, Patch = G.plt, G.Line2D, G.Patch; INK, MUT, LG, BLUE, ORANGE, AQUA, VIO = G.INK, G.MUT, G.LG, G.BLUE, G.ORANGE, G.AQUA, "#8a63c9"; J = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(H, "tables", "json", "*.json"))}; MD = ("A1", "54E", "E70", "E71"); NM = {"A1": "A1", "54E": "54E", "E70": "Exp70", "E71": "Exp71", "P": "P (plain, no steering)"}; COL = {"P": MUT, "A1": BLUE, "54E": ORANGE, "E70": AQUA, "E71": VIO}; MK = {"P": "D", "A1": "o", "54E": "s", "E70": "^", "E71": "v"}; on = lambda k: not WANT or k in WANT; M = np.mean; BN = dict(few="5-10 % of the labels", all="100 % of the labels")      # noqa: E731
T_ = lambda s, n: J[s]["tasks"].index(n)      # noqa: E731


def save(f, n): [f.savefig(os.path.join(H, "figures", f"EXP78_{n}.{e}"), dpi=170, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f); print(n, flush=True)      # noqa: E702


def landscapes(name, items, b, title):
    items = [(s, n, l_) for s, n, l_ in items if s in J and b in J[s]["budgets"]]; ms = [m for m in MD if any(m in J[s]["budgets"][b]["models"] for s, _, _ in items)]
    if not items: return      # noqa: E701
    f, A = plt.subplots(len(items), len(ms), figsize=(2.6 * len(ms) + .9, 2.4 * len(items) + 1.0), layout="constrained", squeeze=False)
    for r, (s, n, lab) in zip(A, items):
        t = T_(s, n); Q = J[s]["budgets"][b]["models"]; Z = {m: M(Q[m]["test"], 0)[:, t] for m in ms if m in Q}; lo, hi = min(z.min() for z in Z.values()), max(z.max() for z in Z.values()); w = max(3 - (hi - lo), 0) / 2; lo, hi = lo - w, hi + w; h = None
        for a, m in zip(r, ms):
            if m not in Z: a.axis("off"); continue      # noqa: E701,E702
            q = Q[m]; h = G.land(a, Z[m], lo, hi, ".1f" if s != "tri" else True); a.scatter(*G.XY[q["v1"][t]], s=215, facecolors="none", edgecolors=ORANGE, lw=2.2, zorder=6)
            if q["state"][t] in ("exact", "neighbourhood", "region"): a.scatter(*G.XY[q["regional"][t]], marker="s", s=330, facecolors="none", edgecolors=INK, lw=1.2, ls=(0, (3, 2)), zorder=6)      # noqa: E701
            for i, (mk, p) in enumerate(zip("^sD", q["best"][t])): a.scatter(*(G.XY[p] + np.array([(-.075, .05), (.075, .05), (0, .1)])[i]), marker=mk, s=17, color=INK, zorder=7)      # noqa: E701
            sp = q["span"][t]; a.text(1.02, .93, f"span {M(sp):.1f}\nrank corr. {q['rho'][t]:.2f}", fontsize=6.8, color=MUT, ha="center", va="top")
        r[0].text(-.3, .43, lab, rotation=90, ha="center", va="center", fontsize=9.5, fontweight="bold"); c = f.colorbar(h, ax=r, shrink=.8, aspect=16, pad=.01); c.outline.set_visible(False); c.ax.tick_params(labelsize=7, length=0)
    [a.set_title(NM[m], fontsize=11, fontweight="bold") for a, m in zip(A[0], ms)]
    f.legend(handles=[*[Line2D([], [], marker=k, color=INK, ls="", ms=5, label=f"choice of seed {d}") for k, d in zip("^sD", K.S)], Line2D([], [], marker="o", mfc="none", mec=ORANGE, mew=2, ls="", ms=11, label="V1 consensus"), Line2D([], [], marker="s", mfc="none", mec=INK, mew=1.2, ls="", ms=11, label="regional consensus, if the seeds agree")], loc="outside lower center", ncol=5, frameon=False, fontsize=8); f.suptitle(f"{title}, four heads, {BN[b]}", fontsize=10.5); save(f, f"{name}_{b}")


cap = lambda s: s[0].upper() + s[1:]      # noqa: E731
if on("L"):
    for b in ("few", "all"):
        landscapes("landscapes_trifeature", [("tri", t, cap(t)) for t in ("shape", "deformation", "texture")], b, "TriFeature, accuracy"); landscapes("landscapes_mmimdb_general", [("mm_general", "weighted F1, 23 genres", "Weighted F1"), ("mm_general", "macro F1, 23 genres", "Macro F1"), ("mm", "mean over genres", "Mean AP")], b, "MM-IMDb"); landscapes("landscapes_avmnist", [("av", "digit", "Digit")], b, "AV-MNIST, accuracy")
        if "mm" in J: g = [J["mm"]["tasks"][i] for i in J["mm"]["budgets"][b]["kept"][:-1]]; [landscapes(f"landscapes_mmimdb_genres_{i // 6 + 1}", [("mm", t, cap(t)) for t in g[i:i + 6]], b, "MM-IMDb, average precision per genre") for i in range(0, len(g), 6)]      # noqa: E701,E702

PT = [("tri", "deformation", "TriFeature: deformation"), ("tri", "texture", "TriFeature: texture"), ("mm_general", "weighted F1, 23 genres", "MM-IMDb: weighted F1"), ("mm", "mean over genres", "MM-IMDb: mean AP"), ("av", "digit", "AV-MNIST: digit")]
if on("S"):                                                          # performance against span
    for b in ("few", "all"):
        q = [x for x in PT if x[0] in J and b in J[x[0]]["budgets"]]; f, A = plt.subplots(1, len(q), figsize=(3.1 * len(q), 3.5), layout="constrained", squeeze=False)
        for a, (s, n, lab) in zip(A[0], q):
            t = T_(s, n); B = J[s]["budgets"][b]; base = {k: M(v["seeds"], 0)[t] for k, v in B["baselines"].items() if k != "P, four heads"}
            for m in MD:
                if m in B["models"]: z = B["models"][m]; x, y = np.array(z["span"][t]), np.array(z["score"]["v1"])[:, t]; a.scatter(x, y, s=16, color=COL[m], alpha=.45, lw=0); a.scatter(x.mean(), y.mean(), s=85, marker=MK[m], color=COL[m], edgecolors="white", lw=1, zorder=4)      # noqa: E701,E702
            k = max(base, key=base.get); a.axhline(base[k], color=MUT, lw=1, ls=(0, (4, 3)), zorder=0); a.text(.98, base[k], f"{k} {base[k]:.1f}", transform=a.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color=MUT); a.set_title(lab, fontsize=9.5); a.set_xlabel("reproducible span (points)"); a.grid(color=G.GRID, lw=.6); a.set_axisbelow(True)
        A[0][0].set_ylabel("test score at the selected preference"); f.legend(handles=[*[Line2D([], [], marker=MK[m], color=COL[m], ls="", ms=8, label=NM[m]) for m in MD if any(m in J[x[0]]["budgets"][b]["models"] for x in q)], Line2D([], [], color=MUT, ls=(0, (4, 3)), lw=1, label="strongest baseline"), Line2D([], [], marker="o", color=MUT, ls="", ms=4, alpha=.6, label="one seed")], loc="outside lower center", ncol=6, frameon=False, fontsize=8.5); f.suptitle(f"Performance and steering, {BN[b]}", fontsize=11); save(f, f"performance_against_span_{b}")

if on("E"):                                                          # label efficiency
    X = ("5 %", "10 %", "25 %", "all"); it = [("tri", 0, "TriFeature: shape"), ("tri", 1, "TriFeature: deformation"), ("tri", 2, "TriFeature: texture"), ("mm", None, "MM-IMDb: mean AP, genres scored at 5 %")]; f, A = plt.subplots(1, 4, figsize=(13, 3.5), layout="constrained")
    for a, (s, t, lab) in zip(A, it):
        for m in ("P",) + MD:
            y, xs = [], []
            for i, b in enumerate(X):
                q = K.L(s, m, "heads", b)
                if q is None: continue      # noqa: E701
                V, T = q
                if s == "mm": ks = K.keep("mm", "5 %"); V, T = np.nanmean(V[..., ks], -1, keepdims=True), T[..., ks].mean(-1, keepdims=True); c = 0      # noqa: E701,E702
                else: c = t      # noqa: E701
                if V.shape[1] == 1: v = T[:, 0, c]      # noqa: E701
                else: v = np.array([T[j, K.v1(V[[k for k in range(len(V)) if k != j]])[c], c] for j in range(len(V))]) if len(V) > 2 else None      # noqa: E701
                if v is not None: y.append((v.mean(), v.min(), v.max())); xs.append(i)      # noqa: E701,E702
            if y: y = np.array(y); a.plot(xs, y[:, 0], color=COL[m], marker=MK[m], ms=6, lw=2, mec="white", label=NM[m], ls=(0, (4, 3)) if m == "P" else "-"); a.fill_between(xs, y[:, 1], y[:, 2], color=COL[m], alpha=.12, lw=0)      # noqa: E701,E702
        a.set_xticks(range(4), ("5 %", "10 %", "25 %", "100 %")); t == 0 and a.set_ylim(97, 100.2); a.set_title(lab, fontsize=9.5); a.grid(axis="y", color=G.GRID, lw=.6); a.set_xlabel("labels")
    A[0].set_ylabel("test score, selected preference"); f.legend(*A[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False, fontsize=8.5); f.suptitle("Label efficiency, four heads: preference chosen on two seeds, score on the third (band: lowest and highest seed)", fontsize=10.5); save(f, "label_efficiency")

RK = {}
for p in glob.glob(os.path.join(K.X, "exp78", "rank", "*.json")):
    d, m = os.path.basename(p)[:-5].split("_"); n, s = m.split("@"); RK.setdefault(d, {}).setdefault(n, {})[int(s)] = json.load(open(p))
if on("R") and RK:                                                   # effective rank and total variance
    PV = [("0.3333|0.3333|0.3333", "centroid"), ("1|0|0", "R"), ("0|1|0", "U1"), ("0|0|1", "U2")]; ds = [d for d in ("tri", "mm", "av") if d in RK]; f, A = plt.subplots(len(ds), 4, figsize=(12.5, 2.7 * len(ds) + .7), layout="constrained", squeeze=False)
    for r, d in zip(A, ds):
        for a, (rep, j, lab) in zip(r, (("enc", 0, "encoders: effective rank"), ("heads", 0, "four heads: effective rank"), ("enc", 1, "encoders: total variance"), ("heads", 1, "four heads: total variance"))):
            ms = [m for m in MD if m in RK[d]]; w = .8 / max(1, len(ms))
            for i, m in enumerate(ms):
                y = np.array([[RK[d][m][s][k][rep][j] for k, _ in PV] for s in RK[d][m]]); x = np.arange(4) + (i - (len(ms) - 1) / 2) * w; a.bar(x, y.mean(0), w * .88, color=COL[m], label=NM[m]); [a.plot(x, v, ls="", marker="o", ms=2.6, color=INK, alpha=.7) for v in y]
            a.set_xticks(range(4), [n for _, n in PV]); a.set_title(f"{K.DS.get(d, d)}, {lab}", fontsize=9); a.grid(axis="y", color=G.GRID, lw=.6); a.set_axisbelow(True)
    h = {t: x for a in A.flat for x, t in zip(*a.get_legend_handles_labels())}; f.legend(h.values(), h.keys(), loc="outside lower center", ncol=4, frameon=False, fontsize=8.5); f.suptitle("Effective rank and variance on test samples, 0 = collapsed (bars: mean, dots: seeds)", fontsize=10.5); save(f, "effective_rank_and_variance")

if on("H"):                                                          # what each head contains
    for b in ("5 %", "all"):
        ms = [m for m in MD if K.L("tri", m, "u1", b) is not None or K.L("tri", m, "heads", b) is not None]; P = [(K.CEN, "centroid"), (K.R, "R"), (K.U1, "U1"), (K.U2, "U2")]; f, A = plt.subplots(len(ms), 4, figsize=(9.6, 2.15 * len(ms) + .6), layout="constrained", squeeze=False)
        for ir, (r, m) in enumerate(zip(A, ms)):
            for a, (p, pn) in zip(r, P):
                Z = np.full((4, 3), np.nan)
                for i, hd in enumerate(("r1", "r2", "u1", "u2")):
                    q = []
                    for s in K.S:
                        d = K._tri(m, s)
                        if d is not None: q.append([np.mean([v[1] for k, v in d[0].items() if k[:3] == (hd, p, K.BUD[b][0]) and k[4] == t] or [np.nan]) for t in ("shape", "deformation", "texture")])      # noqa: E701
                    Z[i] = np.mean(q, 0) if q else np.nan
                a.imshow(Z, cmap=G.CM, vmin=10, vmax=100, aspect="auto"); [a.text(x, y, "–" if np.isnan(Z[y, x]) else f"{Z[y, x]:.0f}", ha="center", va="center", fontsize=9, color="white" if Z[y, x] > 58 else INK) for x in range(3) for y in range(4)]
                a.set_xticks(range(3), ("shape", "deform.", "texture"), fontsize=8); a.set_yticks(range(4), ("$r_1$", "$r_2$", "$u_1$", "$u_2$") if a is r[0] else [""] * 4); a.tick_params(length=0); [v.set_visible(False) for v in a.spines.values()]
                if ir == 0: a.set_title(f"at {pn}", fontsize=9.5)      # noqa: E701
            r[0].set_ylabel(NM[m], fontsize=11, fontweight="bold")
        f.suptitle(f"What a linear probe reads in each head, TriFeature, 3,000 held-out images, {'5 %' if b == '5 %' else '100 %'} of the labels (chance: shape 6.7, others 10)", fontsize=10); save(f, f"head_contents_trifeature_{'5' if b == '5 %' else 'all'}")
