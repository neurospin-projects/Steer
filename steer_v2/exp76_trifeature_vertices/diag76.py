"""Exp76: why V1 does not select the expected vertex on TriFeature. Cached Exp55/56/69 cells only.   python3 diag76.py      -> tables/*.md, tables/diag76.json"""
import json, os, sys, statistics as st      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
MDL = tuple(os.environ.get("DIAG_MODELS", "54E,A1,54B").split(",")); OUTD = os.environ.get("DIAG_OUT", os.path.join(H, "tables")); T = ("shape", "deformation", "texture"); VX = (K.R, K.U1, K.U2); VN = ("R", "U1", "U2"); BG = ("5 %", "10 %", "25 %", "all", "few"); BN = {"all": "100 %", "few": "5-10 %"}; f1 = lambda x: f"{x:.1f}"; nm = K.nm; J = {}; RP = ("heads", "enc", "shared", "unique", "r1", "r2", "u1", "u2", "h1", "h2"); ORD = [K.R, 13, 12, 11, 10, 9, 8, 7, 6, 5, K.U1, 3, 2, 1, K.U2, K.CEN]; assert sorted(ORD) == list(range(16))      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]); w = lambda n, *x: open(os.path.join(OUTD, n), "w").write("\n\n".join(x) + "\n")      # noqa: E731
L = lambda m, r, b, e="heldout": K.L("tri", m, r, b, None if e == "heldout" else "test200")      # noqa: E731
W = np.random.default_rng(76).multinomial(3000, np.ones(3000) / 3000, 2000) / 3000.


def acc(m, r, b, P):
    """bootstrap of the held-out accuracy, mean of seeds and subsets. P: preference per task"""
    n = len(K.seeds("tri", m)); return 100 * (W @ K.correct("tri", m, r, b, np.tile(P, (n, 1))).T)


def v1(V, order):
    """the original rule with the preferences given in another list order: only ties can change"""
    P = [K.PT[i] for i in order]; return K.ix(K.consensus({s: {K.PT[i]: V[s, i] for i in order} for s in range(len(V))}, P, list(range(len(V))))[0])


# 1. all scores
rows = []
for m in MDL:
    for b in BG[:4]:
        V, Q = L(m, "heads", b); Q2 = L(m, "heads", b, "test200")[1]
        for t in range(3):
            for p in ORD: rows.append([m, BN.get(b, b), T[t], nm(p), *[f1(V[s, p, t]) for s in range(len(V))] + ["–"] * (3 - len(V)), *[f1(Q[s, p, t]) for s in range(len(V))] + ["–"] * (3 - len(V)), *[f1(Q2[s, p, t]) for s in range(len(V))] + ["–"] * (3 - len(V))])      # noqa: E701
w("EXP76_table_1_all_scores.md", "# Exp76: every score, four heads", "Selection = validation accuracy (200 images) at 100 %; 5-fold cross-validation inside the labelled images below. Held-out = 3,000 images; test = 200 images. Seeds 42, 43, 44; 54B has one seed.", tab(["Model", "Labels", "Task", "Preference", "sel 42", "sel 43", "sel 44", "held-out 42", "43", "44", "test 42", "43", "44"], rows))
# 2, 3. table of the vertices for every representation
rows, S = [], []
for m in MDL:
    for r in RP:
        for b in BG:
            q = L(m, r, b)
            if q is None: continue      # noqa: E701
            V, Q = q; Q2 = L(m, r, b, "test200")[1]; n = len(V); mv = V.mean(0); mt = Q.mean(0); bv = mv.argmax(0); c = K.v1(V) if n > 1 else bv; rg, inf = K.reg(V) if n > 1 else (bv, [dict(state="one seed")] * 3); bo = mt.argmax(0); B = {k: acc(m, r, b, p) for k, p in dict(vx=np.array(VX), v1=c, bv=bv, bo=bo).items()}
            for t in range(3):
                x = VX[t]; reg = mt[bo[t], t] - mt[x, t]; iv = np.quantile(B["bo"][:, t] - B["vx"][:, t], [.025, .975]); dv = Q[:, c[t], t] - Q[:, x, t]; iw = np.quantile(B["v1"][:, t] - B["vx"][:, t], [.025, .975]); ds = Q[:, bo[t], t] - Q[:, x, t]
                word = "best" if bo[t] == x else "tied with the best" if reg < .05 else "within uncertainty" if iv[0] <= 0 or ds.min() <= 0 else "significantly worse"; d = dict(model=m, rep=r, budget=b, task=T[t], at={k: float(mt[p, t]) for k, p in zip(VN + ("C",), VX + (K.CEN,))}, best_val=nm(bv[t]), v1=nm(c[t]), regional=nm(rg[t]), state=inf[t]["state"], best_test=nm(bo[t]), best_score=float(mt[bo[t], t]), v1_score=float(mt[c[t], t]), regret=float(reg), regret_ci=iv.tolist(), regret_seeds=ds.tolist(), v1_minus_vertex=dv.tolist(), v1_ci=iw.tolist(), word=word, regret200=float(Q2.mean(0)[:, t].max() - Q2.mean(0)[x, t]), v1_minus_vertex200=(Q2[:, c[t], t] - Q2[:, x, t]).tolist(), n100=int((mt[:, t] >= 99.95).sum()), nval100=[int((V[s, :, t] >= 99.95).sum()) for s in range(n)], v1_heldout=nm(K.v1(Q)[t]) if n > 1 else "–", n_tied=int((mt[:, t] >= mt[bo[t], t] - .05).sum())); S.append(d)
                rows.append([m, r, BN.get(b, b), T[t], *[f1(d["at"][k]) for k in ("R", "U1", "U2", "C")], d["best_val"], d["v1"], f"{d['regional']} ({d['state']})", f"{reg:.1f} [{iv[0]:.1f}, {iv[1]:.1f}]", f"{np.mean(dv):+.1f} [{iw[0]:+.1f}, {iw[1]:+.1f}]", f"{d['best_test']} {d['best_score']:.1f}", d["v1_heldout"], f"{d['regret200']:.1f}", word])
w("EXP76_table_2_vertices.md", "# Exp76: the expected vertex against the rest of the simplex", "Held-out accuracy, mean of seeds. Regret: best of the 16 preferences on the held-out images minus the expected vertex, with 95 % interval (resampled images); the best is chosen on the same images, so the regret is overestimated. V1 minus vertex: the preference selected on validation. *V1 on held-out*: diagnostic only, the same rule with 3,000 images instead of the validation scores. Significantly worse = interval above 0 and all seeds.", tab(["Model", "Representation", "Labels", "Task", "R", "U1", "U2", "Centroid", "Best validation", "V1", "Regional", "Expected vertex regret", "V1 minus vertex", "Best on held-out", "V1 on held-out", "Regret, 200 test", "Expected vertex is"], rows)); J["vertices"] = S
# 4. the rule step by step
out = ["# Exp76: V1 consensus step by step, four heads", "Tolerance = mean over the 16 preferences of the standard deviation between seeds. A preference is accepted by a seed if it is within the tolerance of the best score of that seed. Among those accepted by most seeds, the smallest worst rank wins, then the smallest mean rank. **Equal scores receive different ranks, by their position in the list (U2 first, R last of the grid, centroid at the end).** Cells: score, rank, * accepted."]; J["steps"] = {}
for m in [q for q in MDL if q != "54B"]:
    for b in BG:
        V, Q = L(m, "heads", b); o = []
        for t in range(3):
            C = {s: dict(zip(K.PT, V[s, :, t])) for s in range(3)}; pick, eps, a_, wo, me = K.consensus(C, K.PT, [0, 1, 2]); ok = V[:, :, t].max(1, keepdims=True) - V[:, :, t] <= eps; rk = np.array([[sorted(range(16), key=lambda i: -V[s, i, t]).index(p) + 1 for p in range(16)] for s in range(3)]); na = ok.sum(0); tied = np.flatnonzero(na == na.max()); x = VX[t]; pi = K.ix(pick); g = np.random.default_rng(0); alt = [v1(V[:, :, t], g.permutation(16)) for _ in range(200)]; fr = {nm(p): alt.count(p) / 200 for p in sorted(set(alt), key=lambda p: -alt.count(p))}; mid = np.array([[1 + (V[s, :, t] > V[s, p, t]).sum() + ((V[s, :, t] == V[s, p, t]).sum() - 1) / 2 for p in range(16)] for s in range(3)])
            why = "selected" if pi == x else f"not accepted by {3 - na[x]} seed(s), the others by {na.max()}" if na[x] < na.max() else f"accepted, loses on worst rank ({rk[:, x].max()} against {wo})" if rk[:, x].max() > wo else f"accepted, loses on mean rank ({rk[:, x].mean():.1f} against {me:.1f})"; info = dict(tolerance=eps, accepted=[int(k) for k in ok.sum(1)], tied=len(tied), pick=nm(pi), vertex_accepted=ok[:, x].tolist(), vertex_ranks=rk[:, x].tolist(), pick_ranks=rk[:, pi].tolist(), vertex_mid_ranks=mid[:, x].tolist(), why=why, order_share=fr, equal_to_best=[int((V[s, :, t] == V[s, :, t].max()).sum()) for s in range(3)], vertex_equals_best=[bool(V[s, x, t] == V[s, :, t].max()) for s in range(3)]); J["steps"][f"{m} {b} {T[t]}"] = info
            o += [f"### {m}, {BN.get(b, b)}, {T[t]}: tolerance {eps:.2f}, V1 {nm(pi)}, expected {VN[t]}: {why}", tab(["Seed"] + [nm(p) for p in ORD], [[42 + s] + [f"{V[s, p, t]:.1f} ({rk[s, p]}){'*' if ok[s, p] else ''}" for p in ORD] for s in range(3)] + [["accepted by"] + [int(na[p]) for p in ORD], ["worst rank"] + [int(rk[:, p].max()) for p in ORD]]), "Pick when the list order is shuffled (200 times): " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in fr.items())]
        out += o
w("EXP76_table_3_consensus_steps.md", *out)
# 6b. fixed classifier
FX = []
for m in MDL:
    fs = [f for f in (os.path.join(K.X, "exp69", "tri", (m if s == 42 and m[0] != "E" else f"{m}_s{s}") + ".npz") for s in K.S) if os.path.exists(f)]; q = [json.loads(str(np.load(f, allow_pickle=True)["fixed"])) for f in fs]
    for r in ("heads", "enc"):
        for fr in (.1, 1.):
            for t in range(3):
                A = np.array([[np.mean([z["heldout"] for z in y if z["rep"] == r and z["frac"] == fr and z["task"] == T[t] and K.pref(z["pref"]) == p]) for p in range(16)] for y in q]); V = np.array([[np.mean([z["valid"] for z in y if z["rep"] == r and z["frac"] == fr and z["task"] == T[t] and K.pref(z["pref"]) == p]) for p in range(16)] for y in q]); a = A.mean(0); FX.append([m, r, f"{100 * fr:.0f} %", T[t], *[f1(a[p]) for p in VX + (K.CEN,)], nm(int(V.mean(0).argmax())), nm(int(a.argmax())), f1(a.max() - a[VX[t]])])
w("EXP76_table_4_fixed_classifier.md", "# Exp76: one classifier fitted at the centroid, applied at the 16 preferences", "Held-out accuracy. Favours the centroid by construction.", tab(["Model", "Representation", "Labels", "Task", "R", "U1", "U2", "Centroid", "Best validation", "Best on held-out", "Expected vertex regret"], FX)); J["fixed"] = FX
# 7. effect of the weight
rows, J["weight"] = [], []
for m in MDL:
    for r in ("heads", "enc"):
        for b in BG[:4]:
            for e in ("heldout", "test200"):
                Q = L(m, r, b, e)[1]
                for t in range(3):
                    k = t; oth = [j for j in range(3) if j != k]; st_ = {}; lev = {}
                    for j in oth:
                        for p in range(15):
                            g = K.PF[p].copy(); g[j] -= .25; g[k] += .25
                            if g[j] > -1e-9: d = Q[:, K.ix(g), t] - Q[:, p, t]; st_.setdefault(j, []).append(d); lev.setdefault(round(float(K.PF[p][k]), 2), []).append(d)      # noqa: E701,E702
                    q = {VN[j]: np.array(v) for j, v in st_.items()}; al = np.concatenate(list(q.values())); d = dict(model=m, rep=r, budget=b, images=e, task=T[t], per_step={j: v.mean(0).tolist() for j, v in q.items()}, positive=float((al.mean(1) > 0).mean()), level={str(a): float(np.mean(v)) for a, v in sorted(lev.items())}, level_seeds={str(a): np.mean(v, 0).tolist() for a, v in sorted(lev.items())}); J["weight"].append(d)
                    if e == "heldout": rows.append([m, r, BN.get(b, b), T[t], *[f"from {j}: {v.mean():+.1f} ({', '.join(f'{x:+.1f}' for x in v.mean(0))})" for j, v in q.items()], f"{100 * d['positive']:.0f} %", *[f"{x:+.1f}" for x in d["level"].values()]])      # noqa: E701
w("EXP76_table_5_effect_of_the_weight.md", "# Exp76: moving 0.25 of weight to the objective of the task", "Weights sum to 1, so more weight for one objective is always taken from another. Each step moves 0.25 from ONE other objective, the third weight fixed (10 steps per source). Points of held-out accuracy, mean of the steps (seeds). Last columns: effect according to the starting weight.", tab(["Model", "Representation", "Labels", "Task", "Taken from", "Taken from", "Steps that improve", "0 to 0.25", "0.25 to 0.5", "0.5 to 0.75", "0.75 to 1"], rows))
json.dump(J, open(os.path.join(OUTD, "diag76.json"), "w"), indent=1, default=float)
for d in S:
    if d["rep"] == "heads" and d["model"] == "54E": print(d["budget"], d["task"], {k: round(v, 1) for k, v in d["at"].items()}, "bv", d["best_val"], "V1", d["v1"], "reg", d["regional"], "| best", d["best_test"], round(d["best_score"], 1), "regret %.1f [%.1f,%.1f]" % (d["regret"], *d["regret_ci"]), "V1-vx", [round(x, 1) for x in d["v1_minus_vertex"]], d["word"], "V1 heldout", d["v1_heldout"], "n100", d["n100"], d["nval100"])      # noqa: E701
for k, v in J["steps"].items():
    if k.startswith("54E"): print(k, "tol %.2f" % v["tolerance"], v["accepted"], v["why"], "| vertex=best", v["vertex_equals_best"], "n best", v["equal_to_best"], {a: round(x, 2) for a, x in list(v["order_share"].items())[:4]})      # noqa: E701
