"""Exp69 Q7 (what each head exposes), fixed classifier, official protocols.   python3 heads69.py    -> tables/exp69_heads.md, exp69_fixed_classifier.md, exp69_official.md, json/_heads.json"""
import glob, json, os      # noqa: E401

import numpy as np

import lib69 as K
from tables69 import B2, J, M, sm, tab, w      # noqa: F401

REP = ("r1", "r2", "u1", "u2", "shared", "unique", "heads", "enc", "h1", "h2"); PV = (K.CEN, K.R, K.U1, K.U2); O = {}; P = []; NR = dict(K.REPN)
if "tri" in J:
    T = K.tasks("tri"); X = {}
    for b, bn in B2:
        for m in ("54E", "A1", "P", "54B", "C1"):
            c = {r: K.L("tri", m, r, b) for r in REP}; c = {r: q[1] for r, q in c.items() if q}; X[m, b] = c; pv = PV if m in K.STEER else (0,); O[f"{m}|{b}"] = {r: [[round(float(v[:, p, t].mean()), 1) for t in range(3)] for p in pv] for r, v in c.items()}
            P.append(f"### {m}, {bn}{', seed 42 only' if m in ('54B', 'C1') else ''}\n\n" + tab(["Representation"] + [f"{t} at {K.nm(p) if m in K.STEER else 'centroid'}" for t in T for p in pv], [[NR[r]] + [f"{v[:, p, t].mean():.1f}" for t in range(3) for p in pv] for r, v in c.items()]))
    F = dict(shape=0, deformation=1, texture=2); rule = []; need = (("shape", "r1", "u1", K.R), ("shape", "r2", "u2", K.R), ("deformation", "u1", "r1", K.U1), ("texture", "u2", "r2", K.U2))
    for b, bn in B2:
        for m in ("P", "A1", "54E"):
            c = X[m, b]
            for f, own, other, v in need:
                ce = K.CEN if m in K.STEER else 0; d0 = c[own][:, ce, F[f]] - c[other][:, ce, F[f]]; un = {"r1": 1, "r2": 2, "u1": 0, "u2": 0}[own]; row = [m, bn, own, f, K.sg(d0)]
                if m in K.STEER: s_ = lambda p: c[own][:, p, F[f]] - c[own][:, p, un]; e = c[own][:, v] - c[own][:, ce]; row += [K.sg(c[own][:, v, F[f]] - c[other][:, v, F[f]]), K.sg(e[:, F[f]]), K.sg(e[:, un]) + f" ({T[un]})", K.sg(s_(v) - s_(ce))]; O.setdefault("rule", []).append([m, b, own, f, d0.tolist(), (s_(v) - s_(ce)).tolist()])      # noqa: E701,E702,E731
                else: row += ["–"] * 4      # noqa: E701
                rule.append(row)
    P.insert(0, "## TriFeature: known factors (accuracy, 3,000 held-out images; chance: 10 %)\n\nIntended: r1, r2 = shape; u1 = deformation; u2 = texture. The other head: r against u of the same modality.\n\n" + tab(["Model", "Labels", "Head", "Intended factor", "Intended factor: this head - other head, centroid", "Same, at the own vertex", "Intended factor: own vertex - centroid", "Unwanted factor: own vertex - centroid", "Change of (intended - unwanted), rule 5"], rule))
R = []
for s in J:                                                          # real data: no ground truth. Which head helps which task, against the raw modalities
    if s == "tri" or s.endswith("sent"): continue      # noqa: E701
    for b, bn in B2:
        k = K.keep(s, b); raw = [K.L(s, "raw", r, b) for r in (("poster", "plot") if s == "mm" else ("m1", "m2"))]; adv = None if None in raw else (raw[0][1] - raw[1][1])[0, 0, k]
        for m in ("P", "A1", "54E"):
            c = {r: K.L(s, m, r, b) for r in ("r1", "r2", "u1", "u2", "shared", "unique", "heads", "enc")}
            if any(v is None for v in c.values()): continue      # noqa: E701
            ce = K.CEN if m in K.STEER else 0; g = {r: v[1][:, :, k] for r, v in c.items()}; q = [K.title(s), bn, m] + [f"{g[r][:, ce].mean():.1f}" for r in g]; dv = lambda r, p: K.sg((g[r][:, p] - g[r][:, ce]).mean(1)); from scipy.stats import spearmanr      # noqa: E702,E731
            al = [f"{spearmanr(adv, (g[a][:, ce] - g[z][:, ce]).mean(0))[0]:+.2f}" if adv is not None and len(k) > 3 else "–" for a, z in (("u1", "u2"), ("r1", "r2"))]; R.append(q + al + ([dv("u1", K.U1), dv("u2", K.U2), dv("shared", K.R), dv("unique", K.R)] if m in K.STEER else ["–"] * 4))
P.append("## Real datasets: indirect evidence only\n\nMean over tasks at the centroid. Alignment: rank correlation over tasks between (raw vision - raw text) and (head of modality 1 - head of modality 2). It shows that a head carries its own modality, for r as well as u; it does not show that u carries unique information.\n\n" + tab(["Dataset", "Labels", "Model"] + [NR[r] for r in ("r1", "r2", "u1", "u2", "shared", "unique", "heads", "enc")] + ["Alignment u1 - u2", "Alignment r1 - r2", "u1: U1 - centroid", "u2: U2 - centroid", "[r1, r2]: R - centroid", "[u1, u2]: R - centroid"], R))
w("exp69_heads", "Exp69 Q7: what the heads expose", *P)

R = []; fx = {}
for s in J:
    if s.endswith("sent"): continue      # noqa: E701
    for m in ("A1", "54E"):
        for rep in ("heads", "enc"):
            for fr, bn in ((.1, "10 %"), (1., "100 %")):
                Z, V = [], []
                for sd in K.S:
                    p = os.path.join(K.X, "exp69", *(("tri", (m if sd == 42 else f"{m}_s{sd}") + ".npz") if s == "tri" else ("mm", f"{m}@{sd}.npz") if s == "mm" else ("real", s.replace(":", "_").replace("mosei", "mosei_multitask"), f"{m}@{sd}.npz")))
                    if not os.path.exists(p): break      # noqa: E701
                    q = np.load(p, allow_pickle=True); T = list(K.tasks(s)); z = np.full((2, K.NP, len(T), 5), np.nan)
                    if s == "mm":
                        for i, (a, r_, f_, u) in enumerate(zip(q["row_pref"], q["row_rep"], q["row_frac"], q["row_subset"])):
                            if r_ == rep and abs(f_ - fr) < 1e-6: z[0, a, :, u], z[1, a, :, u] = q["valid_ap"][i], q["test_ap"][i]      # noqa: E701
                    else:
                        for r_ in json.loads(str(q["fixed"])):
                            if r_["rep"] == rep and r_["frac"] == fr: z[:, K.pref(r_["pref"]), T.index(r_["task"]), r_["subset"]] = r_["valid"], r_["heldout" if s == "tri" else "test"]      # noqa: E701
                    z = np.nanmean(z, -1)[..., K.keep(s, "10 %" if fr < 1 else "all")]; V.append(z[0]); Z.append(z[1])
                if len(Z) == 3:
                    V, Z = np.array(V), np.array(Z); d = Z - Z[:, [K.CEN]]; g = K.loso(V, Z, "v1") - Z[:, K.CEN]; fx[f"{s}|{m}|{rep}|{bn}"] = Z.mean((0, 2)).tolist(); R.append([K.title(s), m, NR[rep], bn, f"{Z[:, K.CEN].mean():.1f}"] + [f"{d[:, p].mean():+.1f}" for p in (K.R, K.U1, K.U2)] + [f"{d.mean():+.1f}", f"{np.ptp(Z.mean(0), axis=0).mean():.1f}", K.sg(sm(g))])
w("exp69_fixed_classifier", "Exp69: fixed classifier (diagnostic)", "The classifier is fitted at the centroid and applied without change at the other preferences. A large loss means that the preference moves the representation; it does not measure information. Preference chosen on validation scores of two seeds.", tab(["Dataset", "Model", "Representation", "Labels", "Centroid", "R - centroid", "U1 - centroid", "U2 - centroid", "Mean of the 16 - centroid", "Raw span", "V1 selected - centroid"], R))

R, R2 = [], []; pub = json.load(open(os.path.join(K.H, "published.json")))
for s in J:
    if s in ("tri", "mm") or s.endswith("mosei"): continue      # noqa: E701
    fam, ds = s.split(":"); d2 = dict(sent="mosei_multitask").get(ds, ds)
    for pr, lab, me in (("factorcl", "ge0" if ds == "sent" else "gt0", "acc"), ("comm", "gt0", "bal")):
        if fam == "F" and pr == "comm" or fam == "C" and pr == "factorcl": continue      # noqa: E701
        for rep in ("heads", "enc"):
            row = [K.title(s), f"{'FactorCL: ordinary accuracy' if pr == 'factorcl' else 'CoMM: balanced accuracy'}", NR[rep]]
            for m in ("P", "A1", "54E"):
                A = []
                for sd in K.S:
                    p = os.path.join(K.X, "exp69", "real", f"{fam}_{d2}", f"{m}@{sd}.npz")
                    if not os.path.exists(p): break      # noqa: E701
                    v = np.full(K.NP, np.nan)
                    for r_ in json.loads(str(np.load(p, allow_pickle=True)["official"])):
                        if (r_["rep"], r_["label"], r_["protocol"]) == (rep, lab, pr): v[K.pref(r_["pref"])] = r_[me]      # noqa: E701
                    A.append(v)
                if len(A) < 3: row += ["–"] * (1 if m == "P" else 2); continue      # noqa: E701,E702
                A = np.array(A); row.append(f"{A[:, K.CEN].mean():.1f} ± {A[:, K.CEN].std(ddof=1):.1f}")
                if m != "P": V = K.L(s, m, rep, "all")[0][..., K.keep(s, "all")]; z = K.loso(V, A[..., None], "v1")[:, 0]; row.append(f"{z.mean():.1f} ± {z.std(ddof=1):.1f}")      # noqa: E701,E702
            R.append(row + [pub.get(f"{ds}|{pr}", "–")])
w_mm = []
if "mm" in J:
    for m in ("P", "A1", "54E"):
        for rep in ("heads", "enc"):
            A = []
            for sd in K.S:
                q = json.loads(str(np.load(os.path.join(K.X, "exp69", "mm", f"{m}@{sd}.npz"), allow_pickle=True)["released"])) if rep == "heads" else {k.split("|")[1]: v for k, v in json.load(open(os.path.join(K.X, "exp67", "eval", "A", f"{m}@{sd}.json"))).items() if k.startswith("enc|")}; A.append([[q[k][n] for n in ("macro_f1", "weighted_f1", "validation_macro_f1")] for k in sorted(q, key=int)])
            A = np.array(A); C = A[:, -1]
            sel = K.loso(A[..., [2]], A, "v1") if m != "P" else C; sel = np.array([A[j, K.v1(A[[x for x in range(3) if x != j]][..., [2]])[0]] for j in range(3)]) if m != "P" else C
            w_mm.append([m, NR[rep]] + [f"{C[:, i].mean():.1f} ± {C[:, i].std(ddof=1):.1f}" for i in (0, 1)] + (["–"] * 2 if m == "P" else [f"{sel[:, i].mean():.1f} ± {sel[:, i].std(ddof=1):.1f}" for i in (0, 1)]))
    for m in ("comm", "factorcl", "SimCLR"):
        A = []
        for sd in K.S:
            q = json.load(open(os.path.join(K.X, "exp67", "eval", "A", f"{m}@{sd}.json"))); k = max(q, key=lambda z: q[z]["validation_macro_f1"]); A.append([q[k]["macro_f1"], q[k]["weighted_f1"]])
        A = np.array(A); w_mm.append([{"comm": "CoMM"}.get(m, m.replace("factorcl", "FactorCL")), "own output, best on validation"] + [f"{A[:, i].mean():.1f} ± {A[:, i].std(ddof=1):.1f}" for i in (0, 1)] + ["–"] * 2)
w("exp69_official", "Exp69: official protocols", "FactorCL protocol: C = 1, fitted on train, ordinary accuracy; MOSEI label sentiment >= 0. CoMM protocol: C on validation, refit on train + validation, balanced accuracy; label sentiment > 0. All labels. Selected preference: V1 consensus of two seeds on our validation scores, evaluated on the third. Baselines reproduced in Exp62.", tab(["Dataset", "Protocol", "Representation", "P", "A1 centroid", "A1 selected", "54E centroid", "54E selected", "Published / reproduced here: label-free"], R), "## MM-IMDb, released multilabel probe of CoMM\n\nOne common preference for all genres, chosen on validation macro-F1. Published weighted F1 of CoMM with other backbones and data preparation is not directly comparable (Exp67).\n\n" + tab(["Model", "Representation", "Macro-F1, centroid", "Weighted F1, centroid", "Macro-F1, selected", "Weighted F1, selected"], w_mm))
json.dump(dict(tri=O, fixed=fx), open(os.path.join(K.H, "tables", "json", "_heads.json"), "w"))
