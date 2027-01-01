"""Exp89: tables of the report, markdown and LaTeX.   python3 tab89.py -> tables/*.md, latex/tables/*.tex"""
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["x"]; sys.path[:0] = [H, os.path.join(H, "..", "exp69_unified_heads")]
import analyse89 as A                                               # noqa: E402
import lib69 as K                                                   # noqa: E402

D = os.path.join(H, "..", "..", "icml_outputs", "exp89"); O, MG, RM, ES = (json.load(open(os.path.join(D, f + ".json"))) for f in ("results", "margin", "removal", "estimator")); S = (42, 43, 44); FAC = A.FAC if hasattr(A, "FAC") else ("shape", "deformation", "texture"); V = dict(zip(FAC, ("R", "U1", "U2"))); OWN = ("P", "A1", "54E"); NM = {"C": "centroid", "R": "R", "U1": "U1", "U2": "U2"}; LAB = {"CLIP": "CLIP-style"}
rp = lambda m, e=False: ("h1h2" if e else "four heads" if m in OWN else "cat"); z0 = lambda t: t[1:] if t[:1] == "-" and not t.strip("-0.") else t; ms = lambda v, d=1: z0(f"{np.mean(v):.{d}f}") + f" ± {np.std(v, ddof=1):.{d}f}"; sg = lambda c, d=2: f"{c['mean']:+.{d}f}" + ("**" if c["supported"] else "*" if c["consistent"] else "")      # noqa: E731
ROWS = [(m, "C") for m in ("FactorCL", "CoMM", "GMC", "CLIP", "SimCLR", "P")] + [(m, p) for m in ("A1", "54E") for p in ("C", "R", "U1", "U2")]; nm = lambda m, p: LAB.get(m, m) + (f", {NM[p]}" if m in ("A1", "54E") else "")      # noqa: E731


def put(name, head, rows, note=""):
    open(os.path.join(H, "tables", name + ".md"), "w").write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows) + (f"\n{note}\n" if note else ""))
    t = lambda x: str(x).replace("%", r"\%").replace("±", r"$\pm$").replace("**", r"\textsuperscript{$\ast\ast$}").replace("*", r"\textsuperscript{$\ast$}").replace("_", r"\_").replace("textsuperscript{$\\ast\\textsuperscript{$\\ast$}$}", "")      # noqa: E731
    def c(x):
        x = str(x); s = "**" if x.endswith("**") else "*" if x.endswith("*") else ""; x = x[:len(x) - len(s)].replace("%", r"\%").replace("±", r"{\scriptsize$\pm$}").replace("_", r"\_"); x = ("$" + x[0] + "$" + x[1:]) if x[:1] in "+-" and x[1:2].isdigit() else x; return x + ("$^{%s}$" % (r"\ast" * len(s)) if s else "")      # noqa: E702
    open(os.path.join(H, "latex", "tables", name + ".tex"), "w").write(r"\begin{tabular}{" + "l" * (1 if not isinstance(rows[0][1], str) or rows[0][1][:1] in "0123456789+-" else 2) + "r" * (len(head) - (1 if not isinstance(rows[0][1], str) or rows[0][1][:1] in "0123456789+-" else 2)) + "}\n\\toprule\n" + " & ".join(map(c, head)) + " \\\\\n\\midrule\n" + "".join(" & ".join(map(c, r)) + " \\\\\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n")


comp = lambda g: 100 * np.array([g["anova"][0], g["anova"][1], g["anova"][2], g["anova"][3:7].sum(), g["anova"][7]])      # noqa: E731
def variance(name, rows, e):      # noqa: E302
    R = [];  Q = []
    for m, p, r in rows:
        g = [A.G[m, s, r, p] for s in S]; a = np.array([comp(x) for x in g]); t = a.sum(1, keepdims=True); d = 3 if t.mean() < 1 else 1; n = nm(m, p) + (f" {r}" if e else ""); er = [x["spectrum"]["erank"] for x in g]; R.append([n] + [ms(v, d) for v in a.T] + [ms(t, d), ms(er, 0)]); Q.append([n] + [ms(v) for v in (100 * a / t).T] + [ms([x["spectrum"]["participation"] for x in g]), ms([x["spectrum"]["cosine"] for x in g], 2)])
    put(name + "_absolute", ["Output", "Shape", "Deformation", "Texture", "Interactions", "Residual", "Total", "Effective rank"], R, "Variance x 100, unit-norm outputs; mean ± SD of three seeds; 3,000 held-out images."); put(name + "_share", ["Output", "Shape %", "Deformation %", "Texture %", "Interactions %", "Residual %", "Participation", "Mean cosine"], Q, "Share of the total variance.")


variance("T1_variance", [(m, p, rp(m)) for m, p in ROWS], False); variance("T1b_variance_encoders", [(m, p, r) for r in ("h1", "h2") for m, p in [("P", "C"), ("A1", "C"), ("54E", "C"), ("54E", "R"), ("54E", "U1"), ("54E", "U2")]], True)
AC = lambda m, p, f, fr, e=False: [[100 * x for x in O["accuracy_all"]["|".join((m, str(s), "enc" if e and m in OWN else "heads" if m in OWN else "cat", p, f, str(fr)))]] for s in S]      # noqa: E731
R = []
for f in FAC[1:] + FAC[:1]:
    for m, p in [(m, "C") for m in ("FactorCL", "CoMM", "GMC", "CLIP", "SimCLR", "P")] + [(m, p) for m in ("A1", "54E") for p in ("C", V[f])]:
        g = [A.G[m, s, rp(m), p] for s in S]; b = [100 * x[f]["V"] for x in g]; w = [100 * x[f]["Vnot"] for x in g]; d = 4 if np.mean(w) < 1 else 1 if np.mean(b) > 1 else 3; R.append([nm(m, p), f, ms(b, d), ms(w, min(d, 1) if np.mean(w) > 1 else 4), ms([x[f]["J"] for x in g], 4), ms([x[f]["U"]["J"] for x in g], 2), ms([1000 * MG[f"{m}|{s}|{rp(m)}|{p}|{f}"]["heldout"]["median"] for s in S], 1), ms([100 * x["knn"][f, "heldout", 10] for x in g]), ms([a[2] for a in AC(m, p, f, 1.0)]), ms([a[2] for a in AC(m, p, f, .05)])])
put("T2_classes", ["Method", "Factor", "Between", "Within", "Ratio", "Ratio in subspace", "Margin", "10-NN %", "Probe, 100 %", "Probe, 5 %"], R, "Between and within scatter x 100. Ratio in subspace: nine directions of the training class means. Margin: 1,000 x median distance to the closest wrong boundary of the frozen probe, in units of the r.m.s. radius.")

PI = {"C": K.CEN, "R": K.ix((1., 0., 0.)), "U1": K.ix((0., 1., 0.)), "U2": K.ix((0., 0., 1.))}; par = lambda p: PI[p] if p in PI else K.ix(tuple(float(x) for x in p[1:].split("_"))); R = []; SEL = {}      # noqa: E731
for m in ("A1", "54E"):
    for fr in (1.0, .1, .05):
        X = np.zeros((3, 16, 3, 3))
        for p in A.PREF:
            for j, f in enumerate(FAC): X[:, par(p), j] = np.array(AC(m, p, f, fr))[:, :3]      # noqa: E701
        q = {"V1 consensus": [K.v1(np.delete(X[..., 0], i, 0) / 100) for i in range(3)], "regional consensus": [K.reg(np.delete(X[..., 0], i, 0) / 100)[0] for i in range(3)], "centroid": [np.full(3, K.CEN)] * 3, "own vertex": [np.array([PI[V[f]] for f in FAC])] * 3}
        for n, z in q.items(): SEL[m, fr, n] = np.array([[X[i, z[i][j], j, 1:] for j in range(3)] for i in range(3)])      # noqa: E701
for m in ("FactorCL", "CoMM", "GMC", "CLIP", "SimCLR", "P"):
    for fr in (1.0, .1, .05): SEL[m, fr, "-"] = np.array([[a[1:3] for a in AC(m, "C", f, fr)] for f in FAC]).transpose(1, 0, 2)      # noqa: E701
for (m, fr, n), x in SEL.items(): R.append([LAB.get(m, m), n if n != "-" else "none", f"{100 * fr:.0f} %"] + [f"{ms(x[:, j, 1])} ({' / '.join(f'{v:.1f}' for v in x[:, j, 1])})" for j in range(3)] + [ms(x[:, j, 0]) for j in range(3)])      # noqa: E701
R.sort(key=lambda r: -float(r[2][:-2])); put("T3_accuracy_all", ["Method", "Preference", "Labels"] + [f"{f}, held-out (seeds)" for f in FAC] + [f"{f}, 200 test" for f in FAC], R, "Frozen linear probe. Consensus: the preference used on a seed is chosen on the validation scores of the two other seeds (100 % of the labels) or on their cross-validation scores (5 and 10 %).")
tt = lambda d: (d.mean(), 4.303 * d.std(ddof=1) / 3 ** .5); R = []      # noqa: E731
for fr in (1.0, .1, .05):
    for j, f in enumerate(FAC):
        e = SEL["54E", fr, "V1 consensus"][:, j, 1]; r = [f, f"{100 * fr:.0f} %", ms(e)]
        for m in ("FactorCL", "CoMM", "GMC", "CLIP", "SimCLR", "P"): d = e - SEL[m, fr, "-"][:, j, 1]; a, b = tt(d); r.append(f"{a:+.1f}" + ("**" if abs(a) > b else "*" if abs(np.sign(d).sum()) == 3 else ""))      # noqa: E701,E702
        R.append(r)
put("T4_against_others", ["Factor", "Labels", "54E, V1 consensus"] + ["- FactorCL", "- CoMM", "- GMC", "- CLIP-style", "- SimCLR", "- P"], R, "Differences in points, 3,000 held-out images, paired by seed. ** the 95 % t interval excludes zero; * same sign in three seeds.")
R = [[a, r, f] + [sg(O[k.format(r=r, f=f)][n]) for n in "ABD"] + [sg(O[k.format(r=r, f=f)]["own"]), sg(O[k.format(r=r, f=f)]["C"])] for a, k in (("A1: centroid to vertex", "attribution|vertex|A1|{r}|{f}"), ("54E: centroid to vertex", "attribution|vertex|54E|{r}|{f}"), ("54E - A1 at the vertex", "attribution|54E-A1|own vertex|{r}|{f}"), ("54E - A1 at the centroid", "attribution|54E-A1|centroid|{r}|{f}")) for r in ("four heads", "h1h2") for f in FAC]
put("T5_attribution", ["Comparison", "Output", "Factor", "A amplification", "B suppression", "D less leakage", "own capture", "C net"], R, "Natural logarithms; the last column is the sum. ** the 95 % t interval excludes zero; * same sign in three seeds.")
QS = ("V_f", "V_f / V", "- V_not f", "J_f in subspace", "few-label SNR", "discriminant ratio", "- overlap", "effective rank"); R = [[f"{r}, {l_}, {f}"] + [f"{np.nanmean(O[f'link|54E|{r}|{f}|{fr}'][q]['spearman']):+.2f} ({np.nanmean(O[f'link|54E|{r}|{f}|{fr}'][q]['left_out_R2']):.2f})" for q in QS] for r in ("four heads", "h1h2") for fr, l_ in (("1.0", "100 %"), ("0.05", "5 %")) for f in FAC]
put("T6_link", ["Output, labels, factor", "V_f", "V_f / V", "-V_notf", "J_sub", "SNR_m", "discriminant", "-overlap", "eff. rank"], R, "54E: Spearman correlation with accuracy over the 16 preferences, mean of the three seeds; in brackets, R2 on the seed left out.")
R = []
for r in ("heads", "enc"):
    for f in FAC[1:]:
        for fr in (1.0, .05):
            c, v = ([x[2] for x in AC("54E", p, f, fr, r == "enc")] for p in ("C", V[f])); q = {k: [100 * RM[f"54E_s{s}_{k}|{r}|{f}|{fr}"][1] for s in S] for k in ("none", "shape", "random")}; a1 = [100 * RM[f"A1_s{s}_shape|{r}|{f}|{fr}"][1] for s in S]; R.append([{"heads": "four heads", "enc": "h1h2"}[r], f, f"{100 * fr:.0f} %", ms(q["none"]), ms(q["random"]), ms(q["shape"]), ms(v), ms(np.subtract(v, q["shape"])), ms(a1)])
put("T7_removal", ["Output", "Factor", "Labels", "54E centroid", "random directions deleted", "shape deleted", "54E vertex", "vertex - shape deleted", "A1 centroid, shape deleted"], R, "Accuracy, 3,000 held-out images.")
R = [[nm(m, p), r] + [ms([A.G[m, s, r, p]["overlap"][k] for s in S], 2) for k in (("shape", "deformation"), ("shape", "texture"), ("deformation", "texture"), "chance", ("shape", "split half"), ("deformation", "split half"), ("texture", "split half"))] for r in ("four heads", "h1h2") for m, p in [("P", "C"), ("A1", "C"), ("54E", "C"), ("54E", "R"), ("54E", "U1"), ("54E", "U2")]]
put("T8_overlap", ["Output", "Rep.", "S-D", "S-T", "D-T", "chance", "S-S", "D-D", "T-T"], R, "Overlap of nine-dimensional subspaces; chance: permuted labels; last three columns: same factor, two halves of the training images.")
import glob                                                         # noqa: E402
Q = {}
for m in OWN:
    for s in S:
        n = m if s == 42 else f"{m}_s{s}"; c = os.path.join(H, "..", "..", "icml_outputs", *(("exp55_downstream", "cells") if s == 42 else ("exp89", "exp56", n, "cells"))); best = {}
        for f in glob.glob(os.path.join(c, f"*_{n}.npz")):
            for r in json.loads(str(np.load(f, allow_pickle=True)["rows"])):
                if r["rep"] in ("u1", "u2") and r["task"] == "shape" and r["frac"] == 1 and r.get("norm", "unit") == "unit" and r["pref"] in NM: k = (r["rep"], r["pref"], r.get("probe", "linear")); best[k] = max(best.get(k, r), r, key=lambda q: (q["val"], -q["val_loss"]))      # noqa: E701,E702
        for k, r in best.items(): Q.setdefault((m,) + k, []).append((100 * r["test"], 100 * r["heldout"]))      # noqa: E701
R = [[nm(m, p)] + [f"{np.mean([q[1] for q in Q[m, u, p, b]]):.0f} [{np.mean([q[0] for q in Q[m, u, p, b]]):.0f}]" for u in ("u1", "u2") for b in ("linear", "mlp")] for m in OWN for p in NM if (m, "u1", p, "linear") in Q]; print({k: len(v) for k, v in Q.items() if len(v) != 3})
put("T9_shape_in_unique_heads", ["Model", "u1, linear", "u1, MLP", "u2, linear", "u2, MLP"], R, "Shape accuracy, 3,000 held-out images [200 test images], mean of three seeds; chance 6.7 %.")
print(len(os.listdir(os.path.join(H, "tables"))), "tables"); [print(open(os.path.join(H, "tables", n)).read()) for n in ("T9_shape_in_unique_heads.md",)]
