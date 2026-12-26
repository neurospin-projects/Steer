"""Exp80: tables from icml_outputs/exp80.   python3 tables80.py [folder]      -> tables/*.md, tables/exp80.json"""
import json, os, pickle, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); X = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "..", "icml_outputs", "exp80"); sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
DS, SD, MD = {"tri": "TriFeature", "mm": "MM-IMDb", "av": "AV-MNIST"}, (42, 43, 44), ("A1", "54E"); C, R, U1, U2 = K.CEN, K.R, K.U1, K.U2; VX = [("centroid", C), ("R", R), ("U1", U1), ("U2", U2)]; T = os.path.join(H, "tables"); os.makedirs(T, exist_ok=True); D = {(s, d): pickle.load(open(f, "rb")) for s in DS for d in SD if os.path.exists(f := os.path.join(X, f"{s}_s{d}.pkl"))}; DS = {s: n for s, n in DS.items() if (s, 42) in D}; PF = np.array(K.PF); OUT = {}
S = lambda s: [d for d in SD if (s, d) in D]      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]) + "\n"      # noqa: E731
ge = lambda s, m, k, q: np.array([D[s, d][m]["geometry"][k][q] for d in S(s)])      # noqa: E731      seeds first
te = lambda s, m, v, q, sp="test": np.array([D[s, d][m]["tests"][sp][v][q] for d in S(s)])      # noqa: E731
sd3 = lambda v, f=".2f": f"{np.mean(v):{f}} ({', '.join(format(float(x), f) for x in v)})"      # noqa: E731
rk = lambda v: np.argsort(np.argsort(v)).astype(float); rho = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])      # noqa: E731,E702


def w(n, t, b): open(os.path.join(T, f"EXP80_table_{n}.md"), "w").write(f"# Exp80: {t}\n\n{b}\n")      # noqa: E702


def picks(V, how): return np.array([(K.v1 if how == "v1" else lambda a: a.mean(0).argmax(0) if how == "hi" else a.mean(0).argmin(0))(V[[k for k in range(len(V)) if k != j]]) for j in range(len(V))])
def at(Z, P): return np.array([Z[j, P[j], np.arange(Z.shape[2])] for j in range(len(Z))])      # noqa: E302


# 1 ---------------------------------------------------------------- every preference
b = ""
for s, n in DS.items():
    J = json.load(open(os.path.join(H, "..", "exp78_consolidation", "tables", "json", s + ".json"))); g = J["budgets"]["all"]["models"]; tk = [K.PT and t for t in J["tasks"]]; sel = [len(tk) - 1] if s == "mm" else range(len(tk))
    for m in MD:
        rows = []
        for p in [C, R, U1, U2] + [q for q in range(16) if q not in (C, R, U1, U2)]:
            a = lambda q, f: " / ".join(format(float(ge(s, m, k, q)[:, p].mean()), f) for k in (1, 2)); L = np.array([[D[s, d][m]["exp74"][q][p] for q in ("test", "train")] for d in S(s)]).mean(0); rows.append([K.nm(p), a("var_g", ".3g"), a("norm_mean", ".1f"), a("offset_norm", ".1f"), a("var_h", ".3f"), a("erank_h", ".0f"), *[f"{L[0][i]:.2f} / {L[1][i]:.2f}" for i in range(3)], " / ".join(f"{np.array(g[m]['test'])[:, p, t].mean():.1f}" for t in sel)])      # noqa: E731
        b += f"## {n}, {m}\n\n" + tab(["Preference R/U1/U2", "Variance before normalisation", "Mean norm", "Norm of the mean vector", "Variance after normalisation", "Effective rank", "L_R held-out / training", "L_U1", "L_U2", "Score, four heads: " + ", ".join(str(tk[t]) for t in sel)], rows) + "\n"
w("1_every_preference", "every preference", "Mean of three seeds. First number: encoder 1 (image), second: encoder 2 (texture image, text, audio). Variance after normalisation is between 0 (all outputs point in one direction) and 1. Lower losses are better. Scores: 100 % of the labels.\n\n" + b)

# 2 ---------------------------------------------------------------- AV-MNIST, centroid against U1
if "av" in DS:
    rows = []
    for m in MD:
        for nm, p in VX:
            e = te("av", m, ("encoder without head", 0.), "standardised"); et = te("av", m, ("encoder without head", 0.), "standardised", "train"); rows.append([m, nm, sd3(ge("av", m, 1, "norm_mean")[:, p], ".1f"), sd3(ge("av", m, 1, "var_g")[:, p], ".2g"), sd3(ge("av", m, 1, "var_h")[:, p], ".3f"), sd3([D["av", d][m]["exp74"]["test"][p][1] for d in S("av")]), sd3([D["av", d][m]["exp74"]["train"][p][1] for d in S("av")]), sd3(e[:, p, 0, 0]), sd3(et[:, p, 0, 0]), sd3(e[:, p, 0, 2], ".0f")])
    q = []
    for m in MD:
        for d in S("av"):
            v, l_ = np.log(np.array(D["av", d][m]["geometry"][1]["var_h"])), D["av", d][m]["exp74"]["test"][:, 1]; ht = D["av", d][m]["tests"]["test"]["encoder without head", 0.]["standardised"][:, 0, 0]; q.append([m, d, f"{rho(v, l_):.2f}", f"{rho(PF[:, 1], l_):.2f}", f"{rho(v, ht):.2f}"])
    z = []
    for m in MD:
        for ep in (10, 30, 50, 70, 100):
            a = [D["av", d]["snapshots"][m, ep] for d in S("av")]; z.append([m, ep, *[sd3([y["var_h"][1][p] for y in a], ".3f") for p in (C, U1)], *[sd3([y[sp]["loss"][p, 1] for y in a]) for p in (C, U1) for sp in ("test", "train")], sd3([y["test"]["head"]["standardised"][C, 0, 0] for y in a])])
    w("2_avmnist_centroid_and_U1", "AV-MNIST, does U1 recover when the variance recovers?", "Image encoder. Mean (seeds 42, 43, 44).\n\n" + tab(["Model", "Preference", "Mean norm", "Variance before normalisation", "Variance after normalisation", "L_U1, new recordings", "L_U1, training recordings", "U1 loss on the encoder output without head, new", "the same, training", "Top-1 % of the pair, encoder, new"], rows) + "\n## Over the 16 preferences, rank correlation (descriptive)\n\n" + tab(["Model", "Seed", "log variance and L_U1", "weight of U1 and L_U1", "log variance and the loss without head"], q) + "\n## During training (snapshots)\n\nThe penalty starts at epoch 20.\n\n" + tab(["Model", "Epoch", "Variance, centroid", "Variance, U1", "L_U1 new, centroid", "L_U1 training, centroid", "L_U1 new, U1", "L_U1 training, U1", "Loss without head, new, centroid"], z)); OUT["av2"] = rows, q, z

# 3 ---------------------------------------------------------------- multiplication by 1, 0.5, 0.1, 0.01
b = ""; VN = (("a magnitude", "a. |g| multiplied, then normalised (the trained network)"), ("b no renormalisation", "b. h multiplied, not renormalised (hypothetical)"), ("c concentration", "c. distance to the mean multiplied"))
for s, n in DS.items():
    for m in MD:
        rows = []
        for v, vn in VN:
            for x in (1., .5, .1, .01):
                y = ("s", 1.) if x == 1 else (v, x); r = [vn, x]
                for bw in ("kept", "recomputed"):
                    P = te(s, m, y, f"penalty, bandwidth {bw}"); r.append(" / ".join(f"{np.mean([P[:, p, k, 0].mean() for p, k in q]):.3f}" for q in (((R, 0), (R, 1)), ((U1, 0), (U2, 1)), ((C, 0), (C, 1)))))
                r += [" / ".join(f"{te(s, m, y, q)[:, p, i].mean():.2f}" for i, p in ((0, C), (1, C), (2, C))) for q in ("loss", "loss, head undoes it")]
                t0 = list(D[s, 42][m]["downstream"])[0][0]; ts = {"tri": ("shape", "deformation", "texture")}.get(s, (t0,)); f = lambda q: "=" if v == "a magnitude" else " / ".join(f"{np.mean([D[s, d][m]['downstream'][t, 'C', v, x][q] for d in S(s)]):.1f}" for t in ts); r += [f(q) for q in ("same_probe", "new_probe_standardised", "new_probe_not_standardised")]; rows.append(r)      # noqa: E731
        b += f"## {n}, {m}\n\n" + tab(["Version", "Factor", "Penalty at R / own U / centroid, bandwidth kept", "bandwidth recomputed", "L_R / L_U1 / L_U2 at the centroid, trained heads", "the same, head undoes the change", "Same probe", "New probe, standardised", "New probe, not standardised"], rows) + "\n"
w("3_multiplication", "effect of a multiplication on penalty, losses and predictions", "Held-out pairs, mean of three seeds. Penalty without gamma, mean of the two encoders. Probes on [h1, h2] at the centroid, 100 % of the labels; '=': identical by construction, checked for penalty and losses.\n\n" + b)

# 4 ---------------------------------------------------------------- how much of the change of the penalty is concentration
rows, FR = [], {}
for s, n in DS.items():
    for gn, f in (("R heavier than own U", lambda a, c: a > c + 1e-9), ("own U heavier than R", lambda a, c: a < c - 1e-9), ("all unequal", lambda a, c: abs(a - c) > 1e-9)):
        ix = [(p, k) for p in range(16) for k in (0, 1) if f(PF[p, 0], PF[p, k + 1])]
        for sp in ("test", "train"):
            q = lambda m, v, bw="recomputed": np.array([np.mean([z[p, k, 0] for p, k in ix]) for z in te(s, m, v, f"penalty, bandwidth {bw}", sp)]); a, e = q("A1", ("s", 1.)), q("54E", ("s", 1.)); ac, ee = q("A1", ("matched variance", 0.)), q("54E", ("matched variance", 0.)); fr, fb = 100 * (a - ac).mean() / (a - e).mean(), 100 * (ee - e).mean() / (a - e).mean(); FR[s, gn, sp] = dict(a1=a.tolist(), e54=e.tolist(), a1c=ac.tolist(), e54e=ee.tolist(), fraction=fr, fraction_back=fb, a1c_kept=q("A1", ("matched variance", 0.), "kept").tolist())      # noqa: E731
            rows.append([n, gn, "held-out" if sp == "test" else "training", sd3(a, ".3f"), sd3(e, ".3f"), sd3(ac, ".3f"), f"{fr:.0f} %", sd3(ee, ".3f"), f"{fb:.0f} %", "yes" if (a - ac > 0).all() else "no"])
w("4_matched_concentration", "how much of the lower penalty is concentration?", "A1 is set, at each preference, to the variance 54E has there (a concentration where 54E is more concentrated, an expansion where it is less), and 54E to the variance of A1. The bandwidth is recomputed at the centroid, as in training. Penalty without gamma. Fraction: part of the difference A1 minus 54E.\n\n" + tab(["Dataset", "Preferences", "Pairs", "A1", "54E", "A1 concentrated", "Fraction by concentration", "54E expanded", "Fraction lost by expansion", "Concentration lowers the penalty in all seeds"], rows)); OUT["fraction"] = {"|".join(k): v for k, v in FR.items()}

# 5 ---------------------------------------------------------------- preprocessing
b, SP = "", {}
for s, n in DS.items():
    ts = list({k[2] for k in D[s, 42]["A1"]["probes"]}); ts = [t for t in ("shape", "deformation", "texture", "digit", "genres") if t in ts]; PRE = list(dict.fromkeys(k[0] for k in D[s, 42]["A1"]["probes"]))
    for t in ts:
        rows = []
        for pre in PRE:
            r = [pre]
            for m in MD:
                Q = lambda q: np.array([[D[s, d][m]["probes"][pre, p, t][q] for p in range(16)] for d in S(s)]); V, Z = Q("valid"), Q("test"); V, Z = V.reshape(len(V), 16, -1), Z.reshape(len(Z), 16, -1); V, Z = V[..., np.isfinite(V).all((0, 1))], Z[..., np.isfinite(Z).all((0, 1))]; hi, lo, v1 = (at(Z, picks(V.mean(2, keepdims=True) if s == "mm" else V, h) if s != "mm" else np.repeat(picks(V.mean(2, keepdims=True), h), Z.shape[2], 1)).mean(1) for h in ("hi", "lo", "v1")); sp = hi - lo; mz = Z.mean(2); rr = np.mean([rho(mz[a], mz[c]) for a in range(len(mz)) for c in range(a)]); SP[s, t, pre, m] = dict(span=sp.tolist(), centroid=mz[:, C].tolist(), selected=v1.tolist(), rho=float(rr), all=mz.mean(0).tolist(), fixed_C1=np.nanmean(Q("fixed_C1").reshape(len(V), 16, -1), 2).mean(0).tolist()); r += [f"{mz[:, C].mean():.1f}", f"{v1.mean():.1f}", sd3(sp, ".1f"), f"{rr:.2f}"]      # noqa: E731
            rows.append(r)
        b += f"## {n}, {'mean AP of the genres' if t == 'genres' else t}\n\n" + tab(["Preprocessing", *[f"{m} {q}" for m in MD for q in ("centroid", "selected", "span (seeds)", "rank correlation of seeds")]], rows) + "\n"
if "tri" in DS:      # the same on the 200 test images
    rows = []
    for t in ("shape", "deformation", "texture"):
        for pre in PRE:
            r = [t, pre]
            for m in MD:
                Q = lambda q: np.array([[D["tri", d][m]["probes"][pre, p, t][q] for p in range(16)] for d in S("tri")]).reshape(len(S("tri")), 16, -1); V, Z = Q("valid"), Q("test200"); hi, lo, v1 = (at(Z, picks(V, h)).mean(1) for h in ("hi", "lo", "v1")); r += [f"{Z[:, C].mean():.1f}", f"{v1.mean():.1f}", sd3(hi - lo, ".1f")]      # noqa: E731
            rows.append(r)
    b += "## TriFeature, 200 test images\n\n" + tab(["Label", "Preprocessing", *[f"{m} {q}" for m in MD for q in ("centroid", "selected", "span (seeds)")]], rows) + "\n"
w("5_preprocessing", "does the diversity between preferences survive scale control?", "Linear probe on [h1, h2], 100 % of the labels, statistics and probe from training data, regularisation from validation (same grid for all). Span: best and worst preference chosen on the validation scores of two seeds, difference on the third. MM-IMDb: one preference for all genres.\n\n" + b); OUT["spans"] = {"|".join(k): v for k, v in SP.items()}

# 6 ---------------------------------------------------------------- isotropy
rows, b = [], ""
for s, n in DS.items():
    for m in MD:
        for k in (1, 2):
            sprd, no = ge(s, m, k, "direction_spread"), ge(s, m, k, "direction_noise"); o = [p for p in range(16) if p != C]; ck = np.array([D[s, d]["cka"][k] for d in S(s)]); o0 = 16 * MD.index(m); ck = ck[:, o0:o0 + 16, o0:o0 + 16]; rows.append([n, m, k, *[f"{np.exp(sprd[:, p, 1]).mean():.3f}" for p in (R, U1, U2)], *[f"{sprd[:, p, 0].mean():.2f}" for p in (R, U1, U2)], sd3(sprd[:, o, 0].mean(1)), f"{no.mean():.2f}", *[f"{ck[:, C, p].mean():.2f}" for p in (R, U1, U2)], f"{ck[:, [R] * 3 + [U1] * 2 + [U2], [U1, U2, C, U2, C, C]].min(1).mean():.2f}"])
    for k in (1, 2):
        ts = list(D[s, 42]["A1"]["geometry"][k]["explained"]); q = []
        for m in MD:
            for t in ts: e = np.array([D[s, d][m]["geometry"][k]["explained"][t] for d in S(s)]); q.append([m, t, *[f"{100 * e[:, p, 0].mean():.1f}" for _, p in VX], *[("–" if (e[:, C, 0] < .001).any() else "0" if (e[:, p, 0] < .001).any() else f"{np.exp(np.log(np.clip(e[:, p, 1], 1e-12, None) / np.clip(e[:, C, 1], 1e-12, None)).mean()):.2g}") for _, p in VX[1:]]])      # noqa: E701,E702
        b += f"## {n}, encoder {k}: share of the variance explained by each label\n\n" + tab(["Model", "Label", *[f"Share at {v}, %" for v, _ in VX], *[f"Label variance, {v} / centroid" for v, _ in VX[1:]]], q) + "\n"
w("6_isotropy", "isotropic or selective?", "Outputs after normalisation, held-out samples. For every principal direction of the centroid: variance at the preference / variance at the centroid. Geometric mean = overall contraction; spread = standard deviation of the logarithm (0 = isotropic, noise from two halves of the data). CKA: 1 = same representation up to rotation and one global scale.\n\n" + tab(["Dataset", "Model", "Encoder", "Mean ratio, R", "U1", "U2", "Spread, R", "U1", "U2", "Mean spread, 15 preferences (seeds)", "Noise", "CKA with the centroid, R", "U1", "U2", "Smallest CKA, 4 preferences"], rows) + "\n" + b); OUT["isotropy"] = rows
json.dump(OUT, open(os.path.join(T, "exp80.json"), "w"), indent=1, default=str); print("DONE", list(DS), {s: S(s) for s in DS})
