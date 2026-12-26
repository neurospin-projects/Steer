"""Exp83: tables of A, B, D.   python3 an83.py   -> tables/EXP83_table_*.md, exp83.json"""
import glob, json, os, pickle, sys      # noqa: E401

import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr
warnings.filterwarnings('ignore', message='.*constant.*'); H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs", "exp83"); T = os.path.join(H, "tables"); os.makedirs(T, exist_ok=True); SD = (42, 43, 44); MD = ("P", "A1", "54E", "E70", "E71"); NM = {"E70": "Exp70", "E71": "Exp71"}; KN = {"linear": "Linear", "gauss": "Gaussian", "poly2": "Squared", "combo": "Composite (54E)"}
D = {(m, s): pickle.load(open(os.path.join(X, f"{m}_s{s}.pkl"), "rb")) for m in MD for s in SD}; f3 = lambda v, d=3: f"{np.mean(v):.{d}f} ({', '.join(f'{x:.{d}f}' for x in v)})"; ce = lambda m: 0 if m == "P" else 15      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]) + "\n"; w = lambda n, t, b: open(os.path.join(T, f"EXP83_table_{n}.md"), "w").write(f"# Exp83: {t}\n\n{b}"); OUT = {}      # noqa: E731
bt = lambda m, s, rep, k, kn, q: (lambda v: 1 - v[..., 1] / v[..., 0])(D[m, s]["A"][rep, k, kn, q].mean(0)); gl = lambda m, s, rep, k, kn, q: (lambda v: 1 - v[..., 1] / v[..., 0])(D[m, s]["glob"][rep, k, kn, q])      # noqa: E731

# A1 shares at four preferences
rows = []
for m in MD:
    for k in (1, 2):
        for v, p in ((("centroid", 0),) if m == "P" else (("centroid", 15), ("R", 14), ("U1", 4), ("U2", 0))):
            r = lambda fn, *a: np.array([fn(m, s, "h", k, "combo", *a)[p] for s in SD]); o, l_ = r(gl, "shape"), r(bt, "learned"); V = np.array([D[m, s]["A"]["h", k, "combo", "learned"].mean(0)[p, 0] for s in SD]); rows.append([NM.get(m, m), k, v, f"{V.mean():.3f}", f3(o), f"{r(bt, 'shape').mean():.3f}", f3(l_), f"{r(bt, 'random').mean():.3f}", f"{r(bt, 'own private').mean():.3f}", f"{r(bt, 'other private').mean():.3f}", f"{(l_ - o).mean():+.3f}", f"{100 * (l_ / o - 1).mean():+.0f} %" if o.mean() > .01 else "–"])      # noqa: E731
w("1_oracle_and_learned", "B/V with true, learned, random and wrong neighbours", "Composite kernel on normalised outputs, held-out pairs, W/V = 1 - B/V. Exact: pairs of all held-out images with the same shape. The other columns: batches of 128 pairs, as in training.\n\n" + tab(["Model", "Encoder", "Preference", "V", "Exact, true shape", "Graph, true shape", "Graph, learned (54E)", "Random", "Own private factor", "Private factor of the other modality", "Learned - exact", "Relative"], rows))

# A2 error over preferences, all kernels, both representations
rows = []
for rep, rn in (("h", "normalised"), ("g", "not normalised")):
    for kn in KN:
        for m in MD:
            for k in (1, 2):
                o, sh, l_ = (np.stack([fn(m, s, rep, k, kn, q) for s in SD]) for fn, q in ((gl, "shape"), (bt, "shape"), (bt, "learned"))); c = [spearmanr(o[j], l_[j])[0] for j in range(3)] if m != "P" else None; e = np.abs(l_ - o); big = o > .05; OUT[f"{rep}|{kn}|{m}|{k}"] = dict(exact=o.tolist(), graph=sh.tolist(), learned=l_.tolist()); rows.append([rn, KN[kn], NM.get(m, m), k, f"{o.mean():.3f}", f"{np.abs(sh - o).mean():.3f}", f"{e.mean():.3f}", f"{e.max():.3f}", f"{100 * (e[big] / o[big]).mean():.0f} %" if big.any() else "–", "–" if c is None else f"{np.mean(c):.2f} ({min(c):.2f} to {max(c):.2f})"])
w("2_error_all_kernels", "error of the learned decomposition over the 16 preferences", "Against the exact share of shape. The error on W/V has the same size as the error on B/V. Relative error where the exact B/V is above 0.05.\n\n" + tab(["Outputs", "Kernel", "Model", "Encoder", "Exact B/V, mean", "Abs. error, true neighbours", "Abs. error, learned", "Largest", "Relative error, learned", "Spearman over preferences, per seed"], rows))

# A3 purity and sources of the error
rows = []
for m in MD:
    for k in (1, 2):
        c = ce(m); r = lambda fn, q: np.array([fn(m, s, "h", k, "combo", q)[c] for s in SD]).mean(); pu = lambda q, j: np.mean([np.mean([b[j] for b in D[m, s]["purity"][q, k]]) for s in SD]); d_ = 1 - pu("learned", 0); ex = r(gl, "shape"); rows.append([NM.get(m, m), k, *[f"{pu(q, 0):.3f}" for q in ("learned", "learned, all images, 16 neighbours", "random")], f"{pu('learned', 1):.3f}", f"{pu('learned', 2):.3f}", f"{pu('learned', 3):.1f}", f"{ex:.3f}", f"{r(bt, 'learned'):.3f}", f"{ex * (1 - 15 / 14 * d_):.3f}", f"{r(gl, 'learned, all images'):.3f}", f"{r(gl, 'learned, all images, 16 neighbours'):.3f}"])      # noqa: E731
w("3_purity_and_neighbourhood_size", "purity, and the effect of the neighbourhood size", "Centroid. Purity: weight on neighbours with the same shape (chance 0.067). Predicted: exact share x (1 - 15/14 x contamination), equation of random contamination, no free parameter. All images: 2,944 held-out images at once, with the same fraction (1/16) or with 16 effective neighbours.\n\n" + tab(["Model", "Encoder", "Purity, batch", "Purity, all images, 16 neighbours", "Purity, random", "Same own private factor (chance 0.1)", "Same private factor of the other modality", "Effective neighbours", "Exact B/V", "Learned, batch", "Predicted from purity", "Learned, all images, 1/16", "Learned, all images, 16 neighbours"], rows))

# A4 what W contains
rows = []
for m in MD:
    for k in (1, 2):
        for v, p in ((("centroid", 0),) if m == "P" else (("centroid", 15), ("R", 14), ("U1", 4), ("U2", 0))):
            for kn in ("linear", "combo"): S, U, J = (np.array([gl(m, s, "h", k, kn, q)[p] for s in SD]) for q in ("shape", "own private", "shape and own")); rows.append([NM.get(m, m), k, v, KN[kn], f"{100 * S.mean():.1f}", f"{100 * U.mean():.1f}", f"{100 * (J - S - U).mean():.1f}", f"{100 * (1 - J).mean():.1f}", f"{100 * (1 - S).mean():.1f}"])      # noqa: E701,E702
w("4_content_of_W", "what the within share contains", "Percent of V, exact shares on all held-out images. V = shape + own private factor + interaction + rest; W/V = everything but shape. Rest: image-specific variation (nuisances of the rendering, augmentation).\n\n" + tab(["Model", "Encoder", "Preference", "Kernel", "Shape", "Own private factor", "Interaction", "Rest", "W/V"], rows))

# B
LV = (0., .05, .1, .2, .3, .4, .5, .75, 1.); rows, B = [], {}
for m in ("P", "A1", "54E"):
    for (k, v) in D[m, 42]["B"]:
        for kd in ("random", "same private factor"):
            for q in LV:
                Z = [[z for z in D[m, s]["B"][k, v] if z[1] == kd and z[2] == q] for s in SD]; O = [{z[0]: z for z in D[m, s]["B"][k, v] if z[1] == "oracle"} for s in SD]; bv = np.array([np.mean([1 - z[6] / z[5] for z in zz]) for zz in Z]); o = np.array([np.mean([1 - z[6] / z[5] for z in oo.values()]) for oo in O]); de = np.array([np.mean([1 - z[4] for z in zz]) for zz in Z]); err = np.array([np.mean([abs(z[6] / z[5] - oo[z[0]][6] / oo[z[0]][5]) for z in zz]) for zz, oo in zip(Z, O)]); bd = np.array([np.mean([(1 - z[4]) / z[5] for z in zz]) for zz in Z]); viol = np.mean([abs(z[6] - oo[z[0]][6]) > (1 - z[4]) + 1e-9 for zz, oo in zip(Z, O) for z in zz]); nr = np.array([np.mean([z[7] / oo[z[0]][7] for z in zz]) for zz, oo in zip(Z, O)]); cb = np.array([np.mean([z[8] for z in zz]) for zz in Z]); cp = np.array([D[m, s]["grad"][k, v]["pooled_cos"][kd, q] for s in SD]); pn = np.array([D[m, s]["grad"][k, v]["pooled_norm"][kd, q] / D[m, s]["grad"][k, v]["pooled_norm"]["oracle", 0.] for s in SD]); pr = o * (1 - 15 / 14 * de)      # noqa: E501
                B[f"{m}|{k}|{v}|{kd}|{q}"] = dict(delta=de.tolist(), bv=bv.tolist(), oracle=o.tolist(), err=err.tolist(), bound=bd.tolist(), pred=pr.tolist(), cos_batch=cb.tolist(), cos_pooled=cp.tolist(), norm=nr.tolist(), norm_pooled=pn.tolist(), above_bound=float(viol)); rows.append([m, k, v, kd, f"{100 * q:.0f} %", f"{1 - de.mean():.2f}", f"{bv.mean():.3f}", f"{pr.mean():.3f}" if kd == "random" else "–", f"{err.mean():.3f}", f"{bd.mean():.2f}", f"{nr.mean():.2f}", f"{cb.mean():.2f}", f3(cp, 2)])
w("5_corruption", "controlled corruption of perfect neighbourhoods", "Eight batches, five draws per level, three seeds. Error of the penalty at R and at the own U = error of W/V. Bound: worst case, contamination / V. Predicted: B/V (1 - 15/14 contamination). Cosine with the gradient of the perfect neighbours: per draw (one batch), and for the gradient summed over batches and draws.\n\n" + tab(["Model", "Encoder", "Representation at", "Wrong neighbours", "Replaced", "Purity", "B/V", "Predicted", "Abs. error of W/V", "Bound", "Gradient norm / perfect", "Cosine, one batch", "Cosine, summed (seeds)"], rows))
rows = [[m, k, v, *[f3([D[m, s]["grad"][k, v]["pooled_cos"][q, 0.] for s in SD], 2) for q in ("learned", "random weights", "own private")], f"{np.mean([np.mean([z[8] for z in D[m, s]['B'][k, v] if z[1] == 'learned']) for s in SD]):.2f}", f"{np.mean([np.mean(D[m, s]['grad'][k, v]['between_batches']) for s in SD]):.2f}"] for m in ("P", "A1", "54E") for k, v in D[m, 42]["B"]]
w("6_gradient_of_learned_neighbours", "does the learned neighbourhood give the gradient of the true one?", "Cosine with the gradient of W/V for perfect shape neighbours, encoder parameters.\n\n" + tab(["Model", "Encoder", "Representation at", "Learned, summed", "Random, summed", "Own private factor, summed", "Learned, one batch", "Two batches, perfect neighbours"], rows)); OUT["B"] = B; OUT["gradient"] = rows

# D
AC = {(m, s): np.load(os.path.join(X, f"acc_{m}_s{s}.npz"))["O"] for m in ("A1", "54E") for s in SD if os.path.exists(os.path.join(X, f"acc_{m}_s{s}.npz"))}; RP = ("h1", "h2", "r1", "u1", "r2", "u2", "heads"); TK = ("shape", "deformation", "texture"); rows = []
if len(AC) == 6:
    PAIR = [(1, "B/V", "shape", r) for r in ("h1", "r1", "u1", "heads")] + [(1, "W/V", "deformation", r) for r in ("h1", "u1", "r1", "heads")] + [(2, "B/V", "shape", r) for r in ("h2", "r2", "u2", "heads")] + [(2, "W/V", "texture", r) for r in ("h2", "u2", "r2", "heads")]; Dd = {}
    for m in ("A1", "54E"):
        for k, sh, t, r in PAIR:
            for bi, bn in ((0, "5 %"), (1, "100 %")):
                x = [bt(m, s, "h", k, "combo", "learned") * (1 if sh == "B/V" else -1) + (0 if sh == "B/V" else 1) for s in SD]; x2 = [gl(m, s, "h", k, "combo", "own private") for s in SD]; Y = [AC[m, s][RP.index(r), :, TK.index(t), bi] for s in SD]; c = lambda f, mt, sp=1, xx=x: [float(f(a, b[:, sp, mt] * (-1 if mt == 1 else 1))[0]) for a, b in zip(xx, Y)]; rg = lambda v: "constant accuracy" if np.isnan(v).any() else f"{np.mean(v):.2f} ({min(v):.2f} to {max(v):.2f})"; Dd[f"{m}|{k}|{sh}|{t}|{r}|{bn}"] = dict(x=[a.tolist() for a in x], acc=[b[:, 1, 0].tolist() for b in Y], own=[a.tolist() for a in x2], pearson=c(pearsonr, 0), spearman=c(spearmanr, 0), ce=c(spearmanr, 1)); rows.append([m, f"{sh} of encoder {k}", t, r, bn, f"{np.mean([b[:, 1, 0].min() for b in Y]):.0f} to {np.mean([b[:, 1, 0].max() for b in Y]):.0f}", rg(c(pearsonr, 0)), rg(c(spearmanr, 0)), rg(c(spearmanr, 0, 0)), rg(c(spearmanr, 1)), rg(c(spearmanr, 2)), rg(c(spearmanr, 0, 1, x2)) if sh == "W/V" else "–", *["–" if np.isnan(v) else f"{v:.2f}" for v in (spearmanr(np.mean(x, 0), np.mean([b[:, 1, 0] for b in Y], 0))[0], spearmanr(np.ravel(x), np.ravel([b[:, 1, 0] for b in Y]))[0])]])      # noqa: E731
    w("7_shares_and_accessibility", "do the shares follow what a linear probe reads?", "Correlation over the 16 preferences inside each seed: mean (range of the three seeds). Preferences are not independent samples: no p-value. Cross-entropy with its sign changed (higher = better). Last column: exact share of the own private factor instead of W/V.\n\n" + tab(["Model", "Share", "Factor", "Representation", "Labels", "Accuracy range, held-out", "Pearson, accuracy", "Spearman, accuracy", "Spearman, 200 test images", "Spearman, - cross-entropy", "Spearman, margin", "Spearman of the exact private share", "Spearman, mean of the seeds", "Spearman, 48 points pooled"], rows)); OUT["D"] = Dd; q = lambda m, r, t, p, sp: f3([AC[m, s][RP.index(r), p, TK.index(t), 1, sp, 0] for s in SD], 1)      # noqa: E731
    w("8_shape_in_the_unique_heads", "shape and private factors in the unique heads", "Linear probe, 100 % of the labels: mean (seeds). Chance: shape 6.7, others 10.\n\n" + tab(["Model", "Head", "Factor", "Test set", "Centroid", "R", "U1", "U2"], [[m, r, t, n, *[q(m, r, t, p, sp) for p in (15, 14, 4, 0)]] for m in ("A1", "54E") for r, tt in (("u1", ("shape", "deformation")), ("u2", ("shape", "texture"))) for t in tt for sp, n in ((1, "3,000 held-out"), (0, "200 test"))]))
json.dump(OUT, open(os.path.join(T, "exp83.json"), "w")); print("DONE", len(AC), "probe files"); [print("\n".join(open(f).read().split("\n")[4:40])) for f in sorted(glob.glob(os.path.join(T, "*.md"))) if any(q in f for q in sys.argv[1:])]
