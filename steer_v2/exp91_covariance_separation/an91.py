"""Exp91: all tests of the protocol from cov/*.pkl, grad/*.pkl, descent.pkl and the frozen accuracies.   python3 an91.py   -> icml_outputs/exp91/results.json, tables/*.md|tex"""
import glob
import json
import os
import pickle
import sys

import numpy as np
from scipy.stats import rankdata, t as T_

H = os.path.dirname(os.path.abspath(__file__)); IO = os.path.join(H, "..", "..", "icml_outputs"); D = os.path.join(IO, "exp91"); TB = os.path.join(H, "tables"); os.makedirs(TB, exist_ok=True); SD = (42, 43, 44)
PF = [f"g{i / 4:g}_{j / 4:g}_{(4 - i - j) / 4:g}" for i in range(5) for j in range(5 - i)] + ["C"]; PF[14], PF[4], PF[0] = "R", "U1", "U2"; LR = np.array([i for i in range(5) for j in range(5 - i)] + [5]); IX = {p: i for i, p in enumerate(PF)}; V_ = {"C": 15, "R": 14, "U1": 4, "U2": 0}; EST = ("smoother", "graph", "graph+", "projection", "projection corrected", "cross-fitted"); FN = {1: "deformation", 2: "texture"}
R = {(r["model"], r["seed"], r["rep"], r["pref"]): r for f in glob.glob(os.path.join(D, "cov", "*.pkl")) for r in pickle.load(open(f, "rb"))}; RES = {}


def ci(x):
    x = np.asarray(x, float); n = len(x); m, h = x.mean(), T_.ppf(.975, n - 1) * x.std(ddof=1) / n ** .5; return dict(mean=float(m), lo=float(m - h), hi=float(m + h), seeds=[round(float(v), 5) for v in x], consistent=bool((x > 0).all() or (x < 0).all()), supported=bool(abs(m) > h))


def fm(c, d=2, mark=True): return f"{c['mean']:.{d}f}" + ("**" if c["supported"] else "*" if c["consistent"] else "") * mark
def spear(a, b): a, b = rankdata(a), rankdata(b); return float(np.corrcoef(a, b)[0, 1]) if a.std() * b.std() > 0 else np.nan      # noqa: E302,E702


def put(name, title, head, rows, note=""):
    """markdown and LaTeX, same numbers"""
    rows = [[str(c).replace("-0.000", "0.000") if str(c).strip("*") in ("-0.0", "-0.00", "-0.000") else str(c) for c in r] for r in rows]
    open(os.path.join(TB, name + ".md"), "w").write(f"**{title}**\n\n|" + "|".join(head) + "|\n|" + "---|" * len(head) + "\n" + "".join("|" + "|".join(r) + "|\n" for r in rows) + (f"\n{note}\n" if note else ""))
    def tx(s):      # noqa: E306
        s = s.replace("\\", "").replace("%", "\\%").replace("_", "\\_").replace("&", "\\&"); s = s.replace("**", "$^{\\dagger}$") if s[:1] in "-0123456789+." else s; s = s.replace("*", "$^{*}$"); return ("$-$" + s[1:]) if s[:1] == "-" and s[1:2].isdigit() else s
    open(os.path.join(TB, name + ".tex"), "w").write("\\begin{tabular}{" + "l" * 2 + "r" * (len(head) - 2) + "}\\toprule\n" + " & ".join(map(tx, head)) + "\\\\\\midrule\n" + "".join(" & ".join(map(tx, r)) + "\\\\\n" for r in rows) + "\\bottomrule\\end{tabular}\n")


def tr(m, rep, f, prefs=range(16)):
    """(seed, preference) values of f(row)"""
    return np.array([[f(R[m, s, rep, PF[p]]) for p in prefs] for s in SD], float)


# ------------------------------------------------------------- 1. how large is the overlap, and who makes it
def parts(r): k = r["k"]; q = r["truth"]["parts"]; o, a = "DT"[k - 1], "DT"[2 - k]; return [q[o], q[a], q["SD"] + q["ST"] + q["DT"] + q["SDT"], q["0"]]      # noqa: E302,E702


rows, rw2, rw3 = [], [], []
for m in ("P", "A1", "54E"):
    for k in (1, 2):
        for p in (("C",) if m == "P" else ("C", "R", "U1", "U2")):
            q = [R[m, s, f"h{k}", p] for s in SD]; t = [x["truth"] for x in q]; c = lambda f: ci([f(x) for x in t]); tot = lambda x: x["trB"] + x["trW"]; o = "DT"[k - 1]      # noqa: E731
            v = dict(omega=c(lambda x: x["omega"]), absolute=c(lambda x: x["abs"]), shape=c(lambda x: x["trB"] / tot(x)), within=c(lambda x: x["trW"] / tot(x)), own=c(lambda x: x["traces"][o] / tot(x)), haar=c(lambda x: x["haar"]), random=c(lambda x: x["random_labels"]), ratio=c(lambda x: x["omega"] / x["random_labels"]), floor=c(lambda x: x["floor"]), ceiling=c(lambda x: x["ceiling"]), pr_B=c(lambda x: x["pr_B"]), pr_W=c(lambda x: x["pr_W"]), erank_B=c(lambda x: x["erank_B"]), erank_W=c(lambda x: x["erank_W"]), phi=c(lambda x: x["phi"]), own_omega=c(lambda x: x["with"][o]["omega"]), projection=c(lambda x: x["with"][o]["projection"]), angle=c(lambda x: x["with"][o]["angles"].min()), half=c(lambda x: x["oneway_half"]), oneway=c(lambda x: x["oneway"]), test200=ci([x["test200"] for x in q]))
            pt = np.array([parts(x) for x in q]); v["parts"] = [ci(pt[:, j]) for j in range(4)]; sh = np.array([[x["traces"][o], x["traces"]["DT"[2 - k]], sum(x["traces"][e] for e in ("SD", "ST", "DT", "SDT")), x["traces"]["0"]] for x in t]); v["variance parts"] = [ci(z) for z in (sh / sh.sum(1, keepdims=True)).T]; RES[f"overlap|{m}|h{k}|{p}"] = v
            rows.append([f"{m}, encoder {k}", p] + [fm(v[x], d, False) for x, d in (("shape", 3), ("within", 3), ("omega", 3), ("random", 3), ("haar", 3), ("own_omega", 3), ("projection", 3), ("angle", 0), ("pr_B", 1), ("pr_W", 1), ("erank_B", 1), ("erank_W", 1), ("absolute", 5))]); rw2.append([f"{m}, encoder {k}", p] + [f"{100 * x['mean']:.0f}" for x in v["parts"]] + [f"{100 * x['mean']:.0f}" for x in v["variance parts"]]); rw3.append([f"{m}, encoder {k}", p] + [fm(v[x], 3, False) for x in ("omega", "oneway", "half", "test200")] + [fm(ci([x["controls"][n]["omega"] for x in q]), 3, False) for n in ("standardised", "centred, unit rows")])
put("T1_overlap", "Overlap of the shape covariance with all the rest, true labels, 3,000 held-out images", ["Output", "Preference", "Share of shape", "Share of the rest", "Overlap", "Random labels", "Random rotation", "Overlap with own factor only", "Projection overlap, own factor", "Smallest angle (deg)", "Participation ratio B", "Participation ratio W", "Effective rank B", "Effective rank W", "tr(BW)"], rows, "Means of three seeds.")
put("T2_who", "Who makes the overlap? Percent of tr(BW), and percent of the variance of W", ["Output", "Preference", "Own factor", "Other factor", "Interactions", "Residual", "Own factor (of W)", "Other (of W)", "Interactions (of W)", "Residual (of W)"], rw2)
put("T3_checks", "Finite samples and scale controls: overlap", ["Output", "Preference", "Design, 3,000", "Labels, 3,000", "Labels, 1,500", "200 test images", "Standardised", "Centred, unit rows"], rw3)
rows = []
for m in ("P", "A1", "54E"):
    for rep in ("r1", "r2", "u1", "u2", "four heads", "h1h2"):
        for p in (("C",) if m == "P" else ("C", "R", "U1", "U2")):
            t = [R[m, s, rep, p]["truth"] for s in SD]; c = lambda f: ci([f(x) for x in t]); rows.append([f"{m}, {rep}", p] + [fm(c(f), d, False) for f, d in ((lambda x: x["trB"] / (x["trB"] + x["trW"]), 3), (lambda x: x["omega"], 3), (lambda x: x["random_labels"], 3), (lambda x: x["with"]["D"]["omega"], 3), (lambda x: x["with"]["T"]["omega"], 3), (lambda x: x["pr_B"], 1), (lambda x: x["pr_W"], 1))]); RES[f"overlap|{m}|{rep}|{p}"] = dict(omega=c(lambda x: x["omega"]), random=c(lambda x: x["random_labels"]))      # noqa: E731
for m in ("FactorCL", "CoMM"):
    for rep in ("h1", "h2", "h1h2", "cat"):
        if (m, 42, rep, "C") in R: t = [R[m, s, rep, "C"]["truth"] for s in SD]; c = lambda f: ci([f(x) for x in t]); rows.append([f"{m}, {rep}", "-"] + [fm(c(f), d, False) for f, d in ((lambda x: x["trB"] / (x["trB"] + x["trW"]), 3), (lambda x: x["omega"], 3), (lambda x: x["random_labels"], 3), (lambda x: x["with"]["D"]["omega"], 3), (lambda x: x["with"]["T"]["omega"], 3), (lambda x: x["pr_B"], 1), (lambda x: x["pr_W"], 1))]); RES[f"overlap|{m}|{rep}"] = dict(omega=c(lambda x: x["omega"]), random=c(lambda x: x["random_labels"]))      # noqa: E701,E702,E731
put("T4_other_outputs", "The same overlap in the heads, the concatenations and the external methods", ["Output", "Preference", "Share of shape", "Overlap", "Random labels", "With deformation", "With texture", "Participation ratio B", "Participation ratio W"], rows)

# ------------------------------------------------------------- 2. estimators
TRU = {(m, k): tr(m, f"h{k}", lambda r: r["truth"]["omega"]) for m in ("A1", "54E") for k in (1, 2)}


def est(m, k, nm, e, j=0): return np.array([[np.nanmean(R[m, s, f"h{k}", p]["est"][nm][e][:, j]) for p in PF] for s in SD])      # noqa: E302


def score(x, t): return dict(mae=np.abs(x - t).mean(1), bias=(x - t).mean(1), pearson=np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(x, t)]), spearman=np.array([spear(a, b) for a, b in zip(x, t)]), range=np.ptp(t, 1))      # noqa: E302


SC = {(nm, e, m, k): score(est(m, k, nm, e), TRU[m, k]) for nm in R["54E", 42, "h1", "C"]["est"] for e in EST if e in R["54E", 42, "h1", "C"]["est"][nm] for m in ("A1", "54E") for k in (1, 2)}; RES["estimators"] = {"|".join(map(str, q)): {a: [round(float(z), 4) for z in b] for a, b in v.items()} for q, v in SC.items()}
pick = {e: float(np.mean([SC[("learned", 128), e, m, k]["spearman"][0] for m in ("A1", "54E") for k in (1, 2)])) for e in EST}; BEST = max(pick, key=pick.get); RES["choice"] = dict(seed42=pick, chosen=BEST); rows = []
for ref in ("learned", "oracle"):
    for n in (64, 128, 256, 512, 1024, 3000):
        for e in EST:
            if ((ref, n), e, "A1", 1) in SC: rows.append([f"{ref}, n = {n}", e] + [f"{SC[(ref, n), e, m, k][q].mean():.2f}" if q != "mae" else f"{SC[(ref, n), e, m, k][q].mean():.3f}" for m in ("A1", "54E") for k in (1, 2) for q in ("mae", "spearman", "pearson")])      # noqa: E701
put("T5_estimators", "Estimated against true overlap over the 16 preferences (error, Spearman, Pearson; means of the seeds)", ["Groups, batch", "Estimator"] + [f"{m} enc. {k} {q}" for m in ("A1", "54E") for k in (1, 2) for q in ("error", "Spearman", "Pearson")], rows); rows = []
for nm in [q for q in R["54E", 42, "h1", "C"]["est"] if q[0] not in ("learned", "oracle")]:
    for e in dict.fromkeys(("projection", BEST)): rows.append([f"{nm[0]}, {nm[1]:g}", e] + [f"{np.nanmean(SC[nm, e, m, k][q]):.{d}f}" for m in ("A1", "54E") for k in (1, 2) for q, d in (("mae", 3), ("spearman", 2))] if (nm, e, "A1", 1) in SC else None)      # noqa: E701
put("T6_sensitivity", "Sensitivity to bandwidth, shuffled reference and wrong neighbours (128 images)", ["Condition", "Estimator"] + [f"{m} enc. {k} {q}" for m in ("A1", "54E") for k in (1, 2) for q in ("error", "Spearman")], [r for r in rows if r])
x = {(m, k): dict(cross=ci(est(m, k, ("learned", 128), "cross term", 1).mean(1)), cross_trace=ci(est(m, k, ("learned", 128), "cross term", 0).mean(1)), negB=ci(est(m, k, ("learned", 128), "negative", 0).mean(1)), negW=ci(est(m, k, ("learned", 128), "negative", 1).mean(1))) for m in ("A1", "54E") for k in (1, 2)}; RES["cross term"] = {f"{m}|{k}": v for (m, k), v in x.items()}
RES["directions kept"] = {f"{k}|{a}|{b}": float(np.mean([R[m, s, f"h{k}", "C"]["q"][a, b] for m in ("A1", "54E") for s in SD])) for k in (1, 2) for a in ("learned", "oracle") for b in (64, 128, 256, 512, 1024, 3000)}; rows = []
for m in ("A1", "54E"):
    for k in (1, 2):
        t = np.array([[R[m, s, f"h{k}", p]["rkhs truth"][0] for p in PF] for s in SD]); RES[f"rkhs linear agreement|{m}|{k}"] = [spear(a, b) for a, b in zip(t, TRU[m, k])]
        for e in ("graph", "projection", "projection corrected"): x = np.array([[R[m, s, f"h{k}", p]["rkhs"]["learned", 128][e][:, 0].mean() for p in PF] for s in SD]); q = score(x, t); rows.append([f"{m}, encoder {k}", e] + [f"{t.mean():.3f}", f"{x.mean():.3f}", f"{q['mae'].mean():.3f}", f"{q['spearman'].mean():.2f}", f"{np.mean(RES[f'rkhs linear agreement|{m}|{k}']):.2f}"]); RES[f"rkhs|{m}|{k}|{e}"] = {a: [float(z) for z in b] for a, b in q.items()}      # noqa: E701
put("T7_rkhs", "Overlap in the space of the kernel of 54E, 128 images against all images", ["Output", "Estimator", "Truth (kernel)", "Estimate", "Error", "Spearman", "Spearman of kernel and linear truth"], rows)

# ------------------------------------------------------------- 3. accessibility
AC = {(m, s): np.load(os.path.join(IO, "exp83", f"acc_{m}_s{s}.npz"))["O"] for m in ("A1", "54E") for s in SD}; RP = ("h1", "h2", "r1", "u1", "r2", "u2", "heads"); TK = ("shape", "deformation", "texture")
G = {(r["model"], r["seed"], r["rep"], r["pref"]): r for m in ("A1", "54E") for s in SD for r in pickle.load(open(os.path.join(IO, "exp89", "geom", f"{m}_s{s}.pkl"), "rb")) if r["rep"] in ("h1", "h2")}


def acc(m, rep, f, b, j=0): return np.array([AC[m, s][RP.index(rep), :, TK.index(f), b, 1, j] for s in SD])      # noqa: E302
def dm(x): return x - x.mean(-1, keepdims=True)      # noqa: E302


def oos(y, X, by="seed"):
    """R2 out of sample after removing one intercept per seed. y (3, 16), X list of (3, 16)"""
    F = [(np.arange(3) != s, None) for s in range(3)] if by == "seed" else [(None, LR != l_) for l_ in range(6)]; num = den = 0
    for a, b in F:
        if b is None: Y, Z = dm(y), [dm(x) for x in X]; tr_, te = a, ~a; A = np.stack([z[tr_].ravel() for z in Z], 1); c = np.linalg.lstsq(A, Y[tr_].ravel(), rcond=None)[0]; e = Y[te].ravel() - np.stack([z[te].ravel() for z in Z], 1) @ c; num += (e ** 2).sum(); den += (Y[te] ** 2).sum()      # noqa: E701,E702
        else: u = lambda q: q - q[:, b].mean(1, keepdims=True); Y, Z = u(y), [u(x) for x in X]; A = np.stack([z[:, b].ravel() for z in Z], 1); c = np.linalg.lstsq(A, Y[:, b].ravel(), rcond=None)[0]; e = Y[:, ~b].ravel() - np.stack([z[:, ~b].ravel() for z in Z], 1) @ c; num += (e ** 2).sum(); den += (Y[:, ~b] ** 2).sum()      # noqa: E701,E702,E731
    return float(1 - num / den)


rows, rw2 = [], []
for m in ("A1", "54E"):
    for k in (1, 2):
        h, t = f"h{k}", TRU[m, k]; f_ = lambda g: tr(m, h, g); tot = lambda r: r["truth"]["trB"] + r["truth"]["trW"]; sh = f_(lambda r: r["truth"]["trB"] / tot(r)); ow = f_(lambda r: r["truth"]["traces"]["DT"[k - 1]] / tot(r)); eo = est(m, k, ("learned", 128), BEST); ge = lambda g: np.array([[g(G[m, s, h, p]) for p in PF] for s in SD])      # noqa: E731
        Y = {("shape", "100 %", h): acc(m, h, "shape", 1), ("shape", "5 %", h): acc(m, h, "shape", 0), (FN[k], "100 %", h): acc(m, h, FN[k], 1), (FN[k], "5 %", h): acc(m, h, FN[k], 0), (FN[k], "margin", h): acc(m, h, FN[k], 1, 2), (FN[k], "Fisher ratio", h): ge(lambda r: r[FN[k]]["J"]), ("shape", "Fisher ratio", h): ge(lambda r: r["shape"]["J"]), (FN[k], "100 %", f"u{k}"): acc(m, f"u{k}", FN[k], 1), ("shape", "100 %", f"u{k}"): acc(m, f"u{k}", "shape", 1), (FN[k], "100 %", "four heads"): acc(m, "heads", FN[k], 1), (FN[k], "5 %", "four heads"): acc(m, "heads", FN[k], 0), ("-", "effective rank", h): ge(lambda r: r["spectrum"]["erank"]), ("-", "mean cosine", h): ge(lambda r: r["spectrum"]["cosine"])}
        for (f, b, rep), y in Y.items():
            v = dict(spearman_share=[spear(a, c) for a, c in zip(sh, y)], spearman_omega=[spear(a, c) for a, c in zip(t, y)])
            for by in ("seed", "level"): v[by] = dict(share=oos(y, [sh], by), omega=oos(y, [t], by), both=oos(y, [sh, t], by), share2=oos(y, [sh, sh ** 2], by), share2_omega=oos(y, [sh, sh ** 2, t], by), shares=oos(y, [sh, ow], by), shares_omega=oos(y, [sh, ow, t], by), both_estimated=oos(y, [sh, eo], by))      # noqa: E701
            z = [np.linalg.lstsq(np.stack([(dm(q)[i] / dm(q)[i].std()) for q in (sh, t)], 1), dm(y)[i] / (dm(y)[i].std() + 1e-12), rcond=None)[0][1] for i in range(3)]; v["partial slope of omega"] = ci(z); RES[f"access|{m}|{k}|{f}|{b}|{rep}"] = v
            rows.append([f"{m}, encoder {k}", f"{f}, {b}, {rep}"] + [f"{np.mean(v['spearman_share']):.2f}", f"{np.mean(v['spearman_omega']):.2f}"] + [f"{v['seed'][q]:.2f}" for q in ("share", "omega", "both", "share2", "share2_omega", "shares", "shares_omega")] + [fm(v["partial slope of omega"])]); rw2.append([f"{m}, encoder {k}", f"{f}, {b}, {rep}"] + [f"{v['level'][q]:.2f}" for q in ("share", "omega", "both", "share2", "share2_omega", "shares", "shares_omega")])
        du = {"overlap of shape and own directions": f_(lambda r: r["truth"]["with"]["DT"[k - 1]]["projection"]), "share of W in the shape directions": f_(lambda r: r["truth"]["phi"]), "overlap / random labels": f_(lambda r: r["truth"]["omega"] / r["truth"]["random_labels"]), "participation ratio of W": f_(lambda r: r["truth"]["pr_W"]), "participation ratio of B": f_(lambda r: r["truth"]["pr_B"]), "share of shape": sh, "overlap published in Exp89": ge(lambda r: r["overlap"]["shape", FN[k]])}; RES[f"duplicates|{m}|{k}"] = {a: [round(spear(x_, y_), 3) for x_, y_ in zip(t, b)] for a, b in du.items()}
hd = ["Share", "Overlap", "Both", "Share, squared share", "the same + overlap", "Shape and own share", "the same + overlap"]; put("T8_accessibility", "Out-of-sample R2 over preferences (fitted on two seeds, tested on the third)", ["Output", "Outcome", "Spearman, share", "Spearman, overlap"] + hd + ["Partial slope of the overlap"], rows); put("T8b_levels_left_out", "The same with whole levels of the shared weight left out", ["Output", "Outcome"] + hd, rw2)
put("T9_duplicates", "Spearman of the overlap with other measures over the preferences (mean of the seeds)", ["Output", "-"] + list(du), [[f"{m}, encoder {k}", ""] + [f"{np.mean(RES[f'duplicates|{m}|{k}'][a]):.2f}" for a in du] for m in ("A1", "54E") for k in (1, 2)])

# exploratory: does the gain survive without the preferences near R, and with rank in the model?
def oos_(y, X, keep):
    Y, Z, num, den = dm(y[:, keep]), [dm(x[:, keep]) for x in X], 0, 0
    for s in range(3): a = np.arange(3) != s; c = np.linalg.lstsq(np.stack([z[a].ravel() for z in Z], 1), Y[a].ravel(), rcond=None)[0]; num += ((Y[s] - sum(w * z[s] for w, z in zip(c, Z))) ** 2).sum(); den += (Y[s] ** 2).sum()      # noqa: E701,E702
    return float(1 - num / den)


rows = []
for m in ("A1", "54E"):
    for k in (1, 2):
        h, t = f"h{k}", TRU[m, k]; f_ = lambda g: tr(m, h, g); sh = f_(lambda r: r["truth"]["trB"] / (r["truth"]["trB"] + r["truth"]["trW"])); ow = f_(lambda r: r["truth"]["traces"]["DT"[k - 1]] / (r["truth"]["trB"] + r["truth"]["trW"])); er = f_(lambda r: r["truth"]["erank"]); pw = f_(lambda r: r["truth"]["pr_W"]); eo = est(m, k, ("learned", 128), BEST); al = np.ones(16, bool); nr = sh.mean(0) < .9; ratio = f_(lambda r: r["truth"]["omega"] / r["truth"]["random_labels"])      # noqa: E731
        for b, j in (("100 %", 1), ("5 %", 0)):
            y = acc(m, h, FN[k], j); v = dict(share=oos_(y, [sh], al), plus=oos_(y, [sh, t], al), plus_est=oos_(y, [sh, eo], al), rank=oos_(y, [sh, er], al), rank_plus=oos_(y, [sh, er, t], al), far=oos_(y, [sh], nr), far_plus=oos_(y, [sh, t], nr), far_rank=oos_(y, [sh, er], nr), far_rank_plus=oos_(y, [sh, er, t], nr), n=int(nr.sum()), far_range=[float(t[:, nr].min()), float(t[:, nr].max())]); RES[f"robust|{m}|{k}|{b}"] = v; rows.append([f"{m}, encoder {k}", f"{FN[k]}, {b}"] + [f"{v[q]:.2f}" for q in ("share", "plus", "plus_est", "rank", "rank_plus")] + [str(v["n"])] + [f"{v[q]:.2f}" for q in ("far", "far_plus", "far_rank", "far_rank_plus")])
put("T8c_robustness", "Exploratory: out-of-sample R2 for the own private factor with the effective rank as a competitor, and without the preferences where shape exceeds 90 percent of the variance", ["Output", "Outcome", "Share", "+ overlap", "+ estimated overlap", "+ rank", "+ rank + overlap", "Preferences kept", "Share (kept)", "+ overlap (kept)", "+ rank (kept)", "+ rank + overlap (kept)"], rows)

# ------------------------------------------------------------- 4. gradients
GR = {(m, s): pickle.load(open(os.path.join(D, "grad", f"{m}_s{s}.pkl"), "rb")) for m in ("P", "A1", "54E") for s in SD}; LO, QU = GR["P", 42]["losses"], GR["P", 42]["quantities"]; NB, NQ = GR["P", 42]["nb"], GR["P", 42]["nq"]; NL = len(LO); SEPL = [q for q in LO if "|" in q]
PI = {"C": 15, "R": 14, "U1": 4, "U2": 0}


def gram(m, s, k, p, g): q = GR[m, s]["gram"][k, 0 if m == "P" else p]; return q[g] if g != "all" else sum(q.values())      # noqa: E302
def li(a, t): return t * NL + LO.index(a)      # noqa: E302


def cosb(M, a, b, same):
    """mean cosine over batches, same batch or different batches"""
    d = np.sqrt(np.diag(M)); return float(np.mean([M[li(a, t), li(b, u)] / (d[li(a, t)] * d[li(b, u)] + 1e-300) for t in range(NB) for u in range(NB) if (t == u) == same]))


def effect(M, a, q):
    """change of q (held-out) for a unit step along minus the gradient of a (training), mean over pairs of batches, and its cosine"""
    d = np.sqrt(np.diag(M)); i = [NB * NL + u * len(QU) + QU.index(q) for u in range(NQ)]; x = np.array([[M[li(a, t), j] for j in i] for t in range(NB)]); return float(-(x / d[[li(a, t) for t in range(NB)]][:, None]).mean()), float(-(x / d[[li(a, t) for t in range(NB)]][:, None] / d[i][None]).mean())


rows, rw2, rw3 = [], [], []
for m in ("P", "A1", "54E"):
    for k in (1, 2):
        for p in (("C",) if m == "P" else ("C", "R", "U1", "U2")):
            for g in (("base",) if m == "P" else ("base", "r", "u")):
                M = [gram(m, s, k, PI[p], g) for s in SD]; v = {}
                if min(np.diag(x)[li("share", 0)] for x in M) == 0: continue      # noqa: E701
                for q in ("graph+", "graph", "projection", "projection corrected+", "projection corrected", "projection, kernel"): a, o = f"{q} | learned", f"{q} | oracle"; v[q] = dict(oracle=ci([cosb(x, a, o, True) for x in M]), batches=ci([cosb(x, a, a, False) for x in M]), share=ci([cosb(x, a, "share", True) for x in M]), L_R=ci([cosb(x, a, "L_R", True) for x in M]), L_U=ci([cosb(x, a, "L_U", True) for x in M]), oracle_other=ci([cosb(x, a, o, False) for x in M]))      # noqa: E701,E702
                RES[f"gradient|{m}|{k}|{p}|{g}"] = v; gn = {"base": "base", "r": "R adapters", "u": "U adapters"}[g]; q = v["graph+"]; rows.append([f"{m}, encoder {k}", f"{p}, {gn}"] + [fm(v[x]["oracle"]) for x in ("graph+", "projection", "projection corrected+", "projection, kernel")] + [fm(q[x]) for x in ("batches", "share", "L_R", "L_U")] + [fm(ci([cosb(x, "share", "share", False) for x in M]))])
            M = [gram(m, s, k, PI[p], "all") for s in SD]
            for a in ("graph+ | learned", "graph | learned", "projection | learned", "projection corrected+ | learned", "projection corrected+ | oracle", "share"):
                e = {q: (ci([effect(x, a, q)[0] for x in M]), ci([effect(x, a, q)[1] for x in M])) for q in QU}; RES[f"effect|{m}|{k}|{p}|{a}"] = {q: dict(change=u, cosine=c) for q, (u, c) in e.items()}
                if a in ("graph+ | learned", "projection | learned", "projection corrected+ | oracle", "share"): rw2.append([f"{m}, encoder {k}", p + ", " + {"graph+ | learned": "overlap, graph+", "projection | learned": "overlap, projection", "projection corrected+ | oracle": "overlap, true groups", "share": "share B/V"}[a]] + [fm(e[q][1]) for q in QU])      # noqa: E701
put("T10_gradients", "Cosines of the gradient of the overlap (chosen estimator graph+ unless named)", ["Model", "Preference, parameters", "Oracle: graph+", "Oracle: projection", "Oracle: corrected+", "Oracle: kernel", "Two batches", "With the share B/V", "With L_R", "With L_U", "Share B/V: two batches"], rows, "** the 95 % interval over three seeds excludes zero; * same sign in the three seeds.")
put("T11_first_order", "First-order effect on other images of one step that lowers the penalty (cosine, all encoder parameters)", ["Model", "Preference, penalty"] + list(QU), rw2)
nz = {}
for a in ("graph+ | learned", "projection | learned", "projection corrected+ | learned", "projection, kernel | learned"):      # size of the gradient against the value
    x, y = [], []
    for (m, s), o in GR.items():
        for (k, ip, t), hn in o["hnorm"].items(): x.append(o["value"][k, ip][0][t, LO.index(a)]); y.append(hn[LO.index(a)])      # noqa: E701
    nz[a] = spear(x, y), [float(np.mean(np.array(y)[np.argsort(x)[i]])) for i in np.array_split(np.arange(len(x)), 4)], [float(np.mean(np.array(x)[np.argsort(x)[i]])) for i in np.array_split(np.arange(len(x)), 4)]
RES["gradient size against value"] = nz; e = np.array([[[z[1], z[2], z[3]] for z in o["eps"][k]] for o in GR.values() for k in o["eps"]]); RES["eps"] = dict(eps=[z[0] for z in GR["P", 42]["eps"][1, 0]], value=e[:, :, 0].mean(0).tolist(), denominator=[float(f(e[:, 0, 1])) for f in (np.min, np.median, np.max)], norm=e[:, :, 2].mean(0).tolist(), worst_norm_ratio=(e[:, :, 2] / e[:, :1, 2]).min(0).tolist()); RES["float32"] = float(max(v for o in GR.values() for v in o["float32"].values()))
c = {}; [c.setdefault(q[2], []).append(v) for o in GR.values() for q, v in o["cost"].items()]; RES["cost"] = {q: np.median(v, 0).tolist() for q, v in c.items()}; put("T12_cost", "Cost of one evaluation with its gradient, 256 rows, one encoder and preference (H100)", ["Quantity", "-", "Time (ms)", "Memory (MB)"], [[q, "", f"{v[0]:.1f}", f"{v[1]:.1f}"] for q, v in RES["cost"].items()])
DE = pickle.load(open(os.path.join(D, "descent.pkl"), "rb")); rows = []
for m in ("A1", "54E"):
    for k in (1, 2):
        for p in ("C", "R", f"U{k}"):
            for kind in ("overlap", "overlap+", "share"):
                for stp in (1, 30, 200):
                    a = [DE[m, s, k, p]["start"] for s in SD]; b = [dict(DE[m, s, k, p][kind])[stp] for s in SD]; v = {q: ci([y[q] / x_[q] if q not in ("moved",) else y[q] for x_, y in zip(a, b)]) for q in ("true", "shape", "own", "rest", "V", "pr", "pr_B", "pr_W", "fisher_shape", "fisher_own")} | dict(objective_before=ci([DE[m, s, k, p][kind + " start"] for s in SD]), objective_after=ci([y["objective"] for y in b]), moved=ci([y["moved"] for y in b]), shape_before=ci([y["shape"] / y["V"] for y in a]), shape_after=ci([y["shape"] / y["V"] for y in b]), own_before=ci([y["own"] / y["V"] for y in a]), own_after=ci([y["own"] / y["V"] for y in b]), true_before=ci([y["true"] for y in a]), true_after=ci([np.nan_to_num(y["true"]) for y in b])); RES[f"descent|{m}|{k}|{p}|{kind}|{stp}"] = v
                    if stp != 30: rows.append([f"{m}, encoder {k}, {p}", f"{kind}, {stp} steps"] + [fm(v[q], d, False) for q, d in (("moved", 2), ("objective_before", 3), ("objective_after", 3), ("true_before", 3), ("true_after", 3), ("shape_before", 3), ("shape_after", 3), ("own_before", 3), ("own_after", 3), ("pr", 2), ("pr_B", 2), ("pr_W", 2))])      # noqa: E701
put("T13_descent", "Free vectors: what the descent does (ratio = after / before)", ["Start", "Objective", "Displacement", "Objective before", "after", "True overlap before", "after", "Share of shape before", "after", "Own share before", "after", "PR (ratio)", "PR of B (ratio)", "PR of W (ratio)"], rows)

# ------------------------------------------------------------- summary table and decision
rows = []
for m in ("P", "A1", "54E"):
    for p in (("C",) if m == "P" else ("C", "R", "U1", "U2")):
        for k in (1, 2):
            v = RES[f"overlap|{m}|h{k}|{p}"]; eo = ci([np.nanmean(R[m, s, f"h{k}", p]["est"]["learned", 128][BEST][:, 0]) for s in SD]); er = ci([R[m, s, f"h{k}", p]["truth"]["erank"] for s in SD]); ta = [f"{ci(acc(m, f'h{k}', f, 1)[:, IX[p]] if m != 'P' else [np.nan] * 3)['mean']:.1f}" if m != "P" else "-" for f in ("shape", FN[k])]; rows.append([m, f"{p}, encoder {k}", fm(v["shape"], 3, False), fm(v["within"], 3, False), fm(v["omega"], 3, False), fm(eo, 3, False), fm(er, 1, False), *ta])
put("T0_summary", "Summary", ["Model", "Preference", "B/V", "W/V", "Oracle overlap", "Estimated overlap", "Effective rank", "Shape accuracy", "Own factor accuracy"], rows, f"Estimated: {BEST}, 128 images. Linear probe on the encoder output, 100 % of the labels, 3,000 held-out images.")
g2 = {f"{m}|{k}": dict(spearman=float(SC[("learned", 128), BEST, m, k]["spearman"][1:].mean()), mae=float(SC[("learned", 128), BEST, m, k]["mae"][1:].mean()), half_range=float(SC[("learned", 128), BEST, m, k]["range"][1:].mean() / 2)) for m in ("A1", "54E") for k in (1, 2)}
g3 = {f"{k}|{p}": dict(own=RES[f"overlap|54E|h{k}|{p}"]["parts"][0]["mean"], ratio=RES[f"overlap|54E|h{k}|{p}"]["ratio"]["mean"]) for k in (1, 2) for p in ("C", f"U{k}")}
g4 = {f"{k}|{b}": dict(gain=RES[f"access|54E|{k}|{FN[k]}|{b}|h{k}"]["seed"]["both"] - RES[f"access|54E|{k}|{FN[k]}|{b}|h{k}"]["seed"]["share"], slope=RES[f"access|54E|{k}|{FN[k]}|{b}|h{k}"]["partial slope of omega"]) for k in (1, 2) for b in ("100 %", "5 %")}
pr_ = BEST + "+" * (BEST == "projection corrected"); g5 = {f"{m}|{k}|{p}": dict(oracle=RES[f"gradient|{m}|{k}|{p}|base"][pr_]["oracle"], batches=RES[f"gradient|{m}|{k}|{p}|base"][pr_]["batches"]) for m in ("A1", "54E") for k in (1, 2) for p in ("C", "R", f"U{k}")}
g6 = {f"{m}|{k}": dict(own=RES[f"effect|{m}|{k}|U{k}|{pr_} | learned"]["own"]["cosine"], descent={q: RES[f"descent|{m}|{k}|U{k}|overlap+|200"][q]["mean"] for q in ("pr", "pr_B", "shape_before", "shape_after", "own_before", "own_after")}, own_projection=RES[f"effect|{m}|{k}|U{k}|projection | learned"]["own"]["cosine"]) for m in ("A1", "54E") for k in (1, 2)}
RES["decision"] = dict(G2=dict(v=g2, ok=all(x["spearman"] >= .8 and x["mae"] < x["half_range"] for x in g2.values())), G3=dict(v=g3, ok=all(x["own"] >= .25 or x["ratio"] > 1 for x in g3.values())), G4=dict(v=g4, ok=all(any(g4[f"{k}|{b}"]["gain"] >= .05 and g4[f"{k}|{b}"]["slope"]["mean"] < 0 for b in ("100 %", "5 %")) for k in (1, 2))), G5=dict(v=g5, ok=all(x["oracle"]["mean"] >= .5 and min(x["oracle"]["seeds"]) > 0 and x["batches"]["mean"] > .2 for x in g5.values())), G6=dict(v=g6, ok=all(not (x["own"]["supported"] and x["own"]["mean"] < 0) and x["descent"]["pr"] >= .5 and x["descent"]["shape_after"] >= .5 * x["descent"]["shape_before"] and 1 - x["descent"]["shape_after"] >= .5 * (1 - x["descent"]["shape_before"]) for x in g6.values())))
json.dump(RES, open(os.path.join(D, "results.json"), "w"), default=float); print("chosen estimator", BEST, {a: round(b, 2) for a, b in pick.items()})
for g, v in RES["decision"].items(): print(g, "HOLDS" if v["ok"] else "FAILS")      # noqa: E701
