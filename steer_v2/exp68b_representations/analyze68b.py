"""EXP68B analysis (rules of EXP68B_PROTOCOL.md).   python3 analyze68b.py -> tables/exp68b.json, exp68b_all.md, exp68b_answers.md, exp68b_heads_per_genre.md"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp68_removal_strength"), os.path.join(H, "..", "exp67_mmimdb")]
import choose68 as K                                                # noqa: E402
import regional67 as RG                                             # noqa: E402

B = K.B; B.FR.setdefault("25 %", (.25,)); B.EL.setdefault("25 %", np.flatnonzero(np.all([B._Y[B.P.subset(len(B._Y), .25, s)].sum(0) >= B.P.MIN_POS for s in B.P.BUDGETS[.25]], 0)))
FR = ("5 %", "10 %", "5-10 %", "25 %", "100 %"); MAIN = ("h1", "h2", "enc", "r1", "r2", "u1", "u2", "shared", "unique", "m1", "m2", "heads"); CTRL = ("enc_pca512", "enc_rp512", "heads_noL2", "enc_global", "heads_global"); CS = tuple(K.M)
NAME = dict(h1="h1", h2="h2", enc="[h1, h2]", r1="r1", r2="r2", u1="u1", u2="u2", shared="[r1, r2]", unique="[u1, u2]", m1="[r1, u1]", m2="[r2, u2]", heads="[r1, r2, u1, u2]", enc_pca512="[h1, h2], PCA 512", enc_rp512="[h1, h2], random projection 512", heads_noL2="four heads, no L2 step", enc_global="[h1, h2], one global scale", heads_global="four heads, one global scale"); _t = {}


def table(m, s):
    """stored rows of Exp67/68 and the new rows"""
    if (m, s) not in _t:
        E = os.path.join(B.X, "exp68" if "_m" in m else "exp67", "eval", "B", f"{m}@{s}.npz"); d = os.path.join(B.X, "exp68b", "eval"); q = [np.load(f) for f in [E] + sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith(f"{m}@{s}."))]; _t[m, s] = {k: np.concatenate([x[k] for x in q]) for k in ("row_pref", "row_rep", "row_frac", "sel_ap", "test_ap", "test_f1", "test_auc")}
    return _t[m, s]


def load(m, fr, key="sel_ap", rep="enc"):
    o = []
    for s in B.S:
        q = table(m, s); w = []
        for p in range(q["row_pref"].max() + 1):
            z = [q[key][(q["row_rep"] == rep) & np.isclose(q["row_frac"], f) & (q["row_pref"] == p)] for f in B.FR[fr]]; assert all(len(v) == (1 if f == 1 else 3) for v, f in zip(z, B.FR[fr])), (m, s, rep, fr, p, [len(v) for v in z]); w.append(np.mean([v.mean(0) for v in z], 0))
        o.append(w)
    return np.array(o)[:, :, B.EL[fr]]


def regional(V, T):
    n = V.shape[2]; f = lambda s_, t: RG.regional({s: dict(zip(B.PT, V[s, :, t])) for s in s_}, B.PT, s_); full = [f([0, 1, 2], t) for t in range(n)]; o = np.array([[T[a, B.ix(f(K.OTH(a), t)[0]), t] for t in range(n)] for a in range(3)]); return o, sum(x[1]["state"] in ("exact", "neighbourhood", "region") for x in full), [B.ix(x[0]) for x in full]      # noqa: E731


def cell(z):
    c, rep, fr = z; m = K.M[c]; V, T, F, U = (load(m, fr, k, rep) for k in ("sel_ap", "test_ap", "test_f1", "test_auc")); q = K.measures(V, T); s = K.measures(V); g = np.arange(V.shape[2]); lo = [B.v1(V[K.OTH(a)]) for a in range(3)]; w = [V[K.OTH(a)].mean(0) for a in range(3)]; D = B.dc(T)[0]; Dv = B.dc(V)[0]; r, rn, rp = regional(V, T); com = [B.groupick(V[K.OTH(a)], g) for a in range(3)]
    q |= dict(regional=r.mean(1), regional_n=rn, regional_pick=rp, v1_pick=B.v1(V), picks=V.argmax(1), f1=np.array([F[a, lo[a], g].mean() for a in range(3)]), auc=np.array([U[a, lo[a], g].mean() for a in range(3)]), span_genre=np.array([T[a, w[a].argmax(0), g] - T[a, w[a].argmin(0), g] for a in range(3)]), centroid_genre=T[:, B.CEN], common_genre=np.array([T[a, com[a]] for a in range(3)]), specific=np.array([D[a, Dv[K.OTH(a)].mean(0).argmax(0), g].mean() for a in range(3)]), best_grid=T.mean(0).max(0), worst_grid=T.mean(0).min(0), vertex=T[:, [B.R, B.U1, B.U2, B.CEN]].mean(2), exact=int((V.argmax(1) == V.argmax(1)[0]).all(0).sum()), sel={k: s[k] for k in ("centroid", "v1", "stability", "inter", "span")}, landscape=T.mean((0, 2)), landscape_seed=T.mean(2), landscape_sel=V.mean(2)); return z, q


rng = np.random.default_rng(0); sg = B.sg


def paired(d):
    """d (3 seeds, genres): text, better/worse/unclear"""
    b = d.mean(0)[rng.integers(0, d.shape[1], (5000, d.shape[1]))].mean(1); lo, hi = np.percentile(b, (2.5, 97.5)); m = d.mean(1); return f"{sg(m)} [{lo:+.2f}, {hi:+.2f}]", "better" if (m > 0).all() and lo > 0 else "worse" if (m < 0).all() and hi < 0 else "unclear"


def choice(rep, X):
    """rule of EXP68_PROTOCOL.md inside one representation, selection scores"""
    t = {c: {k: np.mean([np.mean(X[c, rep, fr]["sel"][k]) for fr in K.FR]) for k in ("centroid", "v1", "stability", "inter")} for c in CS}; ok = [c for c in CS if c == 0 or (t[c]["v1"] >= t[0.0]["v1"] - .5 and t[c]["centroid"] >= t[0.0]["centroid"] - 1 and t[c]["stability"] >= .5)]; top = max(t[c]["inter"] for c in ok); return min(c for c in ok if t[c]["inter"] > top - .05), ok, t


if __name__ == "__main__":
    for m in K.M.values():
        for s in B.S: table(m, s)      # noqa: E701
    W = [(c, r, fr) for c in CS for r in MAIN + CTRL for fr in FR if not (r in CTRL and fr == "25 %")]
    with mp.get_context("fork").Pool(24) as p: X = dict(p.imap_unordered(cell, W, chunksize=4))      # noqa: E701
    chk = [abs(table(m, s)["test_ap"][(lambda q: (q["row_rep"] == "check_enc") & (q["row_pref"] == p))(table(m, s))][0] - table(m, s)["test_ap"][(lambda q: (q["row_rep"] == "enc") & np.isclose(q["row_frac"], .05) & (q["row_pref"] == p))(table(m, s))][0]).max() for m in K.M.values() for s in B.S for p in range(16)]; print("recomputed joined encoders, largest AP difference with the stored value:", max(chk))
    A = ["# EXP68B: every representation, budget and strength", "", "Generated by analyze68b.py. Test AP, preference chosen on the two other seeds. Mean (seeds 42, 43, 44)."]; f = lambda v: f"{np.mean(v):.1f}"      # noqa: E731
    for fr in FR:
        for c in CS:
            A += ["", f"## {fr} of the labels, strength {c:g}", "", "| Representation | Centroid AP | Selected AP | Macro-F1 | Reproducible span | Seed stability | Gain over global preference | Regional AP | Genres with a regional consensus | Genre-specific effect (SD) | Gain of the genre-specific effect |", "|" + "---|" * 11] + [f"| {NAME[r]} | {f(q['centroid'])} | {f(q['v1'])} | {f(q['f1'])} | {sg(q['span'], 1)} | {q['stability']:.2f} | {sg(q['v1'] - q['common'])} | {f(q['regional'])} | {q['regional_n']} | {q['inter']:.2f} | {sg(q['specific'])} |" for r, q in ((r, X.get((c, r, fr))) for r in MAIN + CTRL) if q]
    open(os.path.join(H, "tables", "exp68b_all.md"), "w").write("\n".join(A) + "\n")
    # answers
    L = ["# EXP68B: answers, frozen rules", "", "Paired differences on the left-out seed: mean (seeds) [95 % interval over genres], verdict."]; V = {}
    for fr in ("5-10 %", "100 %"):
        for ref, t in (("enc", "joined encoders"), ("enc_pca512", "joined encoders reduced to 512 dimensions (PCA)"), ("enc_rp512", "joined encoders, random projection to 512")):
            L += ["", f"## Four heads minus {t}, {fr}", "", "| Strength | Centroid AP | Selected AP | Common-preference AP | Span | Rank correlation | Genre-specific effect (SD) | Gain of the genre-specific effect | Per genre minus common, heads | Per genre minus common, reference |", "|" + "---|" * 10]
            for c in CS:
                h, e = X[c, "heads", fr], X[c, ref, fr]; P_ = {k: paired(h[k] - e[k]) for k in ("centroid_genre", "v1_genre", "common_genre", "span_genre")}; o1, o2 = paired(h["v1_genre"] - h["common_genre"]), paired(e["v1_genre"] - e["common_genre"]); V[f"{fr}|{ref}|{c}"] = {k: v[1] for k, v in P_.items()} | dict(own_heads=o1[1], own_ref=o2[1]); L.append(f"| {c:g} | " + " | ".join(f"{v[0]}, {v[1]}" for v in P_.values()) + f" | {h['stability']:.2f} vs {e['stability']:.2f} | {h['inter']:.2f} vs {e['inter']:.2f} | {sg(h['specific'] - e['specific'])} | {o1[0]}, {o1[1]} | {o2[0]}, {o2[1]} |")
    L += ["", "## Strength chosen by the Exp68 rule inside each representation (selection scores)", "", "| Representation | Chosen | Candidates |", "|---|---|---|"]; CH = {}
    for r in MAIN + CTRL: pick, ok, t = choice(r, X); CH[r] = pick; L.append(f"| {NAME[r]} | {pick:g} | {', '.join(f'{c:g}' for c in ok)} |")      # noqa: E701,E702
    L += ["", "## The conclusions of Exp68, tested for every representation (test)", "", "(a) strengths better than A1 at the selected preference. (b) strengths whose span is at least halfway from A1 to 54E, with their loss of selected AP against A1. (c) strengths where one preference per genre is better than a common one. (d) strengths that satisfy all the frozen conditions.", "", "| Representation | Budget | (a) better than A1 | (b) span halfway: AP against A1 | (c) per genre better than common | (d) all conditions |", "|" + "---|" * 6]; RB = {}
    for r in MAIN + CTRL:
        for fr in ("5-10 %", "100 %"):
            a0, e1 = X[0.0, r, fr], X[1.0, r, fr]; a = [c for c in CS[1:] if paired(X[c, r, fr]["v1_genre"] - a0["v1_genre"])[1] == "better"]; half = (a0["span"].mean() + e1["span"].mean()) / 2; sp = [c for c in CS[1:] if (X[c, r, fr]["span"] > 0).all() and X[c, r, fr]["span"].mean() >= half]; c_ = [c for c in CS if paired(X[c, r, fr]["v1_genre"] - X[c, r, fr]["common_genre"])[1] == "better"]
            d = [c for c in CS[1:] if c in sp and X[c, r, fr]["v1"].mean() >= a0["v1"].mean() - .5 and X[c, r, fr]["centroid"].mean() >= a0["centroid"].mean() - 1 and (X[c, r, fr]["v1"] > X[c, r, fr]["common"]).all()]; RB[f"{r}|{fr}"] = dict(a=a, b=sp, c=c_, d=d); s_ = lambda v: ", ".join(f"{x:g}" for x in v) or "none"; L.append(f"| {NAME[r]} | {fr} | {s_(a)} | " + (", ".join(f"{x:g}: {X[x, r, fr]['v1'].mean() - a0['v1'].mean():+.1f}" for x in sp) or "none") + f"{' (54E span not above A1)' if e1['span'].mean() <= a0['span'].mean() else ''} | {s_(c_)} | {s_(d)} |")      # noqa: E731
    L += ["", "## Selected AP against A1 with the same representation", ""]
    for fr in ("5-10 %", "100 %"): L += [f"**{fr}**", "", "| Representation | " + " | ".join(f"{c:g}" for c in CS[1:]) + " |", "|" + "---|" * 5] + [f"| {NAME[r]} | " + " | ".join(", ".join(paired(X[c, r, fr]["v1_genre"] - X[0.0, r, fr]["v1_genre"])) for c in CS[1:]) + " |" for r in MAIN + CTRL] + [""]      # noqa: E701
    for fr in ("5-10 %", "100 %"):
        L += [f"## Redistribution: AP at R, U1, U2, centroid, {fr}", "", "| Representation | " + " | ".join(f"strength {c:g}" for c in CS) + " |", "|" + "---|" * 6] + [f"| {NAME[r]} | " + " | ".join(" / ".join(f"{v:.1f}" for v in X[c, r, fr]["vertex"].mean(0)) for c in CS) + " |" for r in MAIN] + [""]
    open(os.path.join(H, "tables", "exp68b_answers.md"), "w").write("\n".join(L) + "\n")
    # genres
    G = ["# EXP68B: four concatenated heads, results per genre", "", "V1 = consensus of the three seeds; AP on the left-out seed, preference chosen on the two others."]
    for fr in ("5-10 %", "100 %"):
        el = B.EL[fr]
        for c in CS:
            q, e = X[c, "heads", fr], X[c, "enc", fr]; G += ["", f"## {fr} of the labels, strength {c:g}", "", "| Genre | Seed 42 | Seed 43 | Seed 44 | V1 | Regional | V1 with joined encoders | Centroid AP | Selected AP | Gain over centroid (42, 43, 44) | Gain over the common preference | Span | Selected AP, joined encoders |", "|" + "---|" * 13]
            for t in np.argsort(-B.ADV[el]): G.append(f"| {B.C[el[t]]} | " + " | ".join(B.nm(j) for j in q["picks"][:, t]) + f" | {B.nm(q['v1_pick'][t])} | {B.nm(q['regional_pick'][t])} | {B.nm(e['v1_pick'][t])} | {q['centroid_genre'][:, t].mean():.1f} | {q['v1_genre'][:, t].mean():.1f} | {sg((q['v1_genre'] - q['centroid_genre'])[:, t], 1)} | {(q['v1_genre'] - q['common_genre'])[:, t].mean():+.1f} | {q['span_genre'][:, t].mean():+.1f} | {e['v1_genre'][:, t].mean():.1f} |")      # noqa: E701
    open(os.path.join(H, "tables", "exp68b_heads_per_genre.md"), "w").write("\n".join(G) + "\n")
    jd = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)      # noqa: E731
    P_ = {f"{r}|{fr}": float(np.array([[z["test_ap"][(z["row_rep"] == r) & np.isclose(z["row_frac"], g_)].mean(0) for g_ in B.FR[fr]] for z in (table("P", s) for s in B.S)]).mean((0, 1))[B.EL[fr]].mean()) for r in MAIN for fr in FR}; json.dump(dict(cells={f"{c}|{r}|{fr}": q for (c, r, fr), q in X.items()}, choice=CH, robust=RB, verdict=V, P=P_, check=float(max(chk))), open(os.path.join(H, "tables", "exp68b.json"), "w"), default=jd); print("\n".join(L))
