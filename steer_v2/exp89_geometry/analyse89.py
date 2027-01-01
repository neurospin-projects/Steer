"""Exp89: tables and tests from geom/*.pkl and the stored frozen probes.      python3 analyse89.py  -> icml_outputs/exp89/results.json, tables/*.md|tex"""
import glob
import json
import os
import pickle
import sys

import numpy as np
from scipy.stats import norm, rankdata, t as T_

H = os.path.dirname(os.path.abspath(__file__)); IO = os.path.join(H, "..", "..", "icml_outputs"); D = os.path.join(IO, "exp89"); FAC = ("shape", "deformation", "texture"); SEEDS = (42, 43, 44); EFF = ("S", "D", "T", "SD", "ST", "DT", "SDT", "0")
VERT = {"shape": "R", "deformation": "U1", "texture": "U2"}; REPN = {"four heads": "heads", "h1h2": "enc", "cat": "cat", "heads": "heads", "r1r2": "r1r2", "u1u2": "u1u2", **{b: b for b in ("h1", "h2", "r1", "r2", "u1", "u2")}}
G = {}
for f in glob.glob(os.path.join(D, "geom", "*.pkl")):
    for r in pickle.load(open(f, "rb")): G[r["model"], r["seed"], r["rep"], r["pref"]] = r      # noqa: E701
PREF = sorted({k[3] for k in G if k[0] == "54E"}); OTHERS = ("FactorCL", "CoMM", "GMC", "CLIP", "SimCLR")


def scores():
    """frozen probe: {(model, seed, rep, pref, task, budget): (validation or cross-validation, test, heldout, C)}; C chosen as in the protocol, low budgets averaged over the 5 subsets"""
    Q = {}
    for m in ("P", "A1", "54E") + OTHERS:
        for s in SEEDS:
            own = m in ("P", "A1", "54E"); nm = m if own and s == 42 else f"{m}_s{s}"; cells = os.path.join(IO, "exp89", "exp56", nm, "cells") if own and s != 42 else os.path.join(IO, "exp55_downstream", "cells"); fs = [f for f in glob.glob(os.path.join(cells, f"*_{nm}.npz")) if os.path.basename(f).split("_")[0] in ("full", "cvlow", "cvrep", "cvrepmore", "labrep", "labels", "cv25")] + glob.glob(os.path.join(IO, "exp69", "tri", nm + ".npz")); B = {}
            for f in fs:
                for r in json.loads(str(np.load(f, allow_pickle=True)["rows"])):
                    if r.get("norm", "unit") != "unit" or r.get("probe", "linear") != "linear" or r["frac"] < 1 and "cv" not in r: continue      # noqa: E701
                    B.setdefault((r["rep"], r["pref"], r["task"], r["frac"], r["subset"]), {})[r["C"]] = r
            for (rep, p, t, fr, sub), c in B.items():
                r = max(c.values(), key=(lambda q: (q["val"], -q["val_loss"])) if fr == 1 else (lambda q: (q["cv"], -q["cv_loss"]))); Q.setdefault((m, s, rep, p, t, fr), []).append((r["val"] if fr == 1 else r["cv"], r["test"], r["heldout"], r["C"]))
    return {k: tuple(np.mean(v, 0)) for k, v in Q.items()}


def ci(x):
    x = np.asarray(x, float); n = len(x); h = T_.ppf(.975, n - 1) * x.std(ddof=1) / n ** .5; return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), seeds=[float(v) for v in x], consistent=bool((x > 0).all() or (x < 0).all()), supported=bool(abs(x.mean()) > h))


AC = scores(); lg = lambda v: float(np.log(max(v, 1e-6)))      # noqa: E731
def spear(a, b): a, b = rankdata(a), rankdata(b); return float(np.corrcoef(a, b)[0, 1]) if a.std() * b.std() > 0 else float("nan")      # noqa: E302,E702


def terms(r, f):
    q = r[f]; u = q["U"]; return dict(A=lg(q["V"]), own=lg(u["psi"]), B=-lg(q["Vnot"]), D=-lg(u["phi"]), C=lg(u["J"]))


def quantities(r, f, fr):
    q = r[f]; j = FAC.index(f); m = {1.0: {"shape": 160}.get(f, 240), .1: {"shape": 16}.get(f, 24), .05: {"shape": 8}.get(f, 12)}[fr]; return {"V_f": q["V"], "V_f / V": q["V"] / r["anova"].sum(), "- V_not f": -q["Vnot"], "J_f": q["J"], "J_f in subspace": q["U"]["J"], "- leakage phi_f": -q["U"]["phi"], "- overlap": -np.mean([v for k, v in r["overlap"].items() if f in k and k[1] in FAC and k[0] in FAC]), "effective rank": r["spectrum"]["erank"], "total variance": r["anova"].sum(), "discriminant ratio": q["lda"]["J"], "few-label SNR": q["snr"][m], "CKA with labels": q["cka"], "V_residual": r["anova"][7]}


def main():
    o = {}
    # 1. decomposition, all models
    o["anova"] = {f"{m}|{rep}|{p}": dict(mean=np.mean(x := np.array([G[m, s, rep, p]["anova"] for s in SEEDS]), 0).tolist(), sd=x.std(0, ddof=1).tolist(), total=float(x.sum(1).mean()), share=(x / x.sum(1, keepdims=True)).mean(0).tolist(), share_sd=(x / x.sum(1, keepdims=True)).std(0, ddof=1).tolist()) for (m, s0, rep, p) in G if s0 == 42}
    # 2. attribution: centroid -> own vertex; A1 -> 54E at the same preference
    for rep in ("four heads", "h1h2"):
        for f in FAC:
            for m in ("A1", "54E"):
                d = [{k: v - terms(G[m, s, rep, "C"], f)[k] for k, v in terms(G[m, s, rep, VERT[f]], f).items()} for s in SEEDS]; o[f"attribution|vertex|{m}|{rep}|{f}"] = {k: ci([q[k] for q in d]) for k in d[0]}
            for p, nm in ((VERT[f], "own vertex"), ("C", "centroid")):
                d = [{k: v - terms(G["A1", s, rep, p], f)[k] for k, v in terms(G["54E", s, rep, p], f).items()} for s in SEEDS]; o[f"attribution|54E-A1|{nm}|{rep}|{f}"] = {k: ci([q[k] for q in d]) for k in d[0]}
            for fr in (1., .1, .05):
                for te, i in (("test", 1), ("heldout", 2)):
                    a = lambda m, s, p: 100 * AC[m, s, REPN[rep], p, f, fr][i]      # noqa: E731
                    o[f"accuracy|{rep}|{f}|{fr}|{te}"] = {"54E vertex - centroid": ci([a("54E", s, VERT[f]) - a("54E", s, "C") for s in SEEDS]), "A1 vertex - centroid": ci([a("A1", s, VERT[f]) - a("A1", s, "C") for s in SEEDS]), "54E - A1 at vertex": ci([a("54E", s, VERT[f]) - a("A1", s, VERT[f]) for s in SEEDS]), "54E - A1 at centroid": ci([a("54E", s, "C") - a("A1", s, "C") for s in SEEDS])}
    # 3. interference inside U_f, overlaps
    for rep in ("four heads", "h1h2"):
        for m in ("P", "A1", "54E"):
            for p in ("C", "R", "U1", "U2") if m != "P" else ("C",):
                R = [G[m, s, rep, p] for s in SEEDS]; o[f"overlap|{m}|{rep}|{p}"] = {"|".join(k) if isinstance(k, tuple) else k: [float(r["overlap"][k]) for r in R] for k in R[0]["overlap"]}; o[f"parts|{m}|{rep}|{p}"] = {f: np.mean([r[f]["U"]["parts"] for r in R], 0).tolist() for f in FAC}
    # 4. which quantity explains accuracy
    for rep in ("four heads", "h1h2"):
        for m in ("A1", "54E"):
            for f in FAC:
                for fr in (1., .1, .05):
                    X = [[quantities(G[m, s, rep, p], f, fr) for p in PREF] for s in SEEDS]; Y = np.array([[AC[m, s, REPN[rep], p, f, fr][2] for p in PREF] for s in SEEDS]); LY = np.log(Y.clip(.001, .999) / (1 - Y.clip(.001, .999))); e = {}
                    for k in X[0][0]:
                        x = np.array([[q[k] for q in z] for z in X]); pos = (x > 0).all(); z = np.log(x) if pos else x; er = []
                        for h in range(3):
                            tr = [i for i in range(3) if i != h]; b = np.polyfit(z[tr].ravel(), LY[tr].ravel(), 1); er.append(float("nan") if LY[h].std() < 1e-9 else 1 - ((np.polyval(b, z[h]) - LY[h]) ** 2).sum() / ((LY[h] - LY[h].mean()) ** 2).sum())
                        e[k] = dict(spearman=[spear(x[i], Y[i]) for i in range(3)], beyond=[spear(a, b) for a, b in zip(x - x.mean(0), Y - Y.mean(0))], left_out_R2=er)
                    o[f"link|{m}|{rep}|{f}|{fr}"] = e
        for f in FAC:
            for fr in (1., .1, .05):      # paired differences 54E - A1 at the same preference and seed
                e = {}; dy = [[AC["54E", s, REPN[rep], p, f, fr][2] - AC["A1", s, REPN[rep], p, f, fr][2] for p in PREF] for s in SEEDS]; Q = {m: [[quantities(G[m, s, rep, p], f, fr) for p in PREF] for s in SEEDS] for m in ("A1", "54E")}
                for k in Q["A1"][0][0]: e[k] = [spear([b[k] - a[k] for a, b in zip(Q["A1"][i], Q["54E"][i])], dy[i]) for i in range(3)]      # noqa: E701
                o[f"link|54E-A1|{rep}|{f}|{fr}"] = e
    # 5. few-label formula against the observed nearest-mean rule
    a, b, c = [], [], []
    for k, r in G.items():
        if "centroid_rule" in r:
            for (f, m), v in r["centroid_rule"].items(): a.append(norm.cdf(r[f]["snr"][m])); b.append(v[1]); c.append((k[0], f, m))      # noqa: E701
    a, b = np.array(a), np.array(b); o["formula"] = dict(n=len(a), mean_abs_error=float(abs(a - b).mean()), worst=float(abs(a - b).max()), correlation=float(np.corrcoef(a, b)[0, 1]), by_m={m: float(np.mean([abs(x - y) for x, y, q in zip(a, b, c) if q[2] == m])) for m in (1, 4, 8, 12, 24)}); pickle.dump((a, b, c), open(os.path.join(D, "formula.pkl"), "wb"))
    # 6. added after the first look (exploratory): absolute changes by component, split of the few-label signal-to-noise, prediction P2, 200-image set, controls
    comp = lambda r: dict(zip(("shape", "deformation", "texture"), r["anova"][:3])) | dict(interactions=r["anova"][3:7].sum(), residual=r["anova"][7], total=r["anova"].sum())      # noqa: E731
    for rep in ("four heads", "h1h2", "h1", "h2", "r1", "r2", "u1", "u2"):
        for m in ("A1", "54E"):
            for p in ("R", "U1", "U2"):
                a_, b_ = ([comp(G[m, s, rep, q]) for s in SEEDS] for q in ("C", p)); o[f"change|{m}|{rep}|{p}"] = {k: ci([100 * (y[k] - x[k]) for x, y in zip(a_, b_)]) for k in a_[0]} | {f"log {k}/residual": ci([lg(y[k] / y["residual"]) - lg(x[k] / x["residual"]) for x, y in zip(a_, b_)]) for k in ("deformation", "texture") if min(z[k] for z in a_ + b_) > 1e-4}
        o[f"change|54E-A1|{rep}|C"] = {k: ci([100 * (comp(G["54E", s, rep, "C"])[k] - comp(G["A1", s, rep, "C"])[k]) for s in SEEDS]) for k in ("shape", "deformation", "texture", "interactions", "residual", "total")}
    mm = {"shape": 8, "deformation": 12, "texture": 12}
    def split(r, f): q = r[f]; i = 1 / mm[f]; a_, b_ = (1 + i) * max(q["dNd"], 0), (2 * i + i * i) * q["trN2"]; return dict(signal=lg(q["dist2_mean"]), noise=-.5 * lg(a_ + b_), total=lg(q["snr"][mm[f]]), log_trN2=lg(q["trN2"]), log_dNd=lg(max(q["dNd"], 1e-6)), log_trN=lg(q["Vnot"]), share_trN2=b_ / (a_ + b_))      # noqa: E306,E702
    for rep in ("four heads", "h1h2"):
        for f in FAC:
            for m in ("A1", "54E"): d = [{k: v - split(G[m, s, rep, "C"], f)[k] for k, v in split(G[m, s, rep, VERT[f]], f).items()} for s in SEEDS]; o[f"snr|vertex|{m}|{rep}|{f}"] = {k: ci([q[k] for q in d]) for k in d[0]} | dict(level_share_trN2=float(np.mean([split(G[m, s, rep, "C"], f)["share_trN2"] for s in SEEDS])))      # noqa: E701,E702
            d = [{k: v - split(G["A1", s, rep, VERT[f]], f)[k] for k, v in split(G["54E", s, rep, VERT[f]], f).items()} for s in SEEDS]; o[f"snr|54E-A1|{rep}|{f}"] = {k: ci([q[k] for q in d]) for k in d[0]}
            g_ = lambda a1, b1, fr: [100 * (AC[(*a1[:1], s, REPN[rep], a1[1], f, fr)][2] - AC[(*b1[:1], s, REPN[rep], b1[1], f, fr)][2]) for s in SEEDS]      # noqa: E731
            o[f"P2|{rep}|{f}"] = {n: ci(np.subtract(g_(x, y, .05), g_(x, y, 1.))) for n, x, y in (("54E vertex - centroid", ("54E", VERT[f]), ("54E", "C")), ("54E - A1 at vertex", ("54E", VERT[f]), ("A1", VERT[f])))}
    for rep in ("four heads", "h1h2"):
        for m in ("A1", "54E"):
            for f in FAC:
                for c in ("standardised", "centred, unit rows"):
                    d = [{k: v - terms(G[m, s, rep, "C"]["controls"][c], f)[k] for k, v in terms(G[m, s, rep, VERT[f]]["controls"][c], f).items()} for s in SEEDS]; o[f"control|{c}|{m}|{rep}|{f}"] = {k: ci([q[k] for q in d]) for k in d[0]}
    o["test200"] = {f"{m}|{rep}|{p}|{f}": [float(G[m, s, rep, p]["test200"][f][0]) for s in SEEDS] + [float(G[m, s, rep, p][f]["V"]) for s in SEEDS] for (m, s0, rep, p) in G if s0 == 42 and rep in ("four heads", "h1h2", "cat") for f in FAC}
    o["class"] = {f"{m}|{rep}|{p}|{f}": {k: [float(v) for v in x] for k, x in dict(between=[G[m, s, rep, p][f]["V"] for s in SEEDS], within=[G[m, s, rep, p][f]["Vnot"] for s in SEEDS], ratio=[G[m, s, rep, p][f]["J"] for s in SEEDS], lda_ratio=[G[m, s, rep, p][f]["lda"]["J"] for s in SEEDS], dist_min=[G[m, s, rep, p][f]["dist2_min"] for s in SEEDS], cka=[G[m, s, rep, p][f]["cka"] for s in SEEDS], knn10=[G[m, s, rep, p]["knn"][f, "heldout", 10] for s in SEEDS], knn10_test=[G[m, s, rep, p]["knn"][f, "test", 10] for s in SEEDS], erank=[G[m, s, rep, p]["spectrum"]["erank"] for s in SEEDS], participation=[G[m, s, rep, p]["spectrum"]["participation"] for s in SEEDS], cosine=[G[m, s, rep, p]["spectrum"]["cosine"] for s in SEEDS]).items()} for (m, s0, rep, p) in G if s0 == 42 for f in FAC}
    o["accuracy_all"] = {"|".join(map(str, k)): [float(x) for x in v] for k, v in AC.items() if k[2] in ("heads", "enc", "cat")}
    json.dump(o, open(os.path.join(D, "results.json"), "w"), indent=1); return o


if __name__ == "__main__":
    o = main(); sh = lambda c: f"{c['mean']:+.2f}{'**' if c['supported'] else '*' if c['consistent'] else ''}"      # noqa: E731
    print("variance components (x100 of unit norm): S D T SD ST DT SDT residual | total")
    for k in ["P|four heads|C"] + [f"{m}|four heads|{p}" for m in ("A1", "54E") for p in ("C", "R", "U1", "U2")] + ["FactorCL|cat|C", "FactorCL|heads|C", "CoMM|cat|C", "GMC|cat|C", "CLIP|cat|C", "SimCLR|cat|C"]: q = o["anova"][k]; print(f"{k:22s}", " ".join(f"{100 * v:6.1f}" for v in q["mean"]), "|", f"{100 * q['total']:.1f}")      # noqa: E701,E702
    print("\nattribution, change of log J in subspace = A amplification + own capture + B suppression + D less leakage   (* consistent, ** supported)")
    for k, v in o.items():
        if k.startswith("attribution") and "four heads" in k: print(f"{k[12:]:45s}", " ".join(f"{n} {sh(c)}" for n, c in v.items()))      # noqa: E701
    print("\naccuracy, heldout, points")
    for k, v in o.items():
        if k.startswith("accuracy|four heads") and "heldout" in k: print(f"{k[9:]:40s}", " | ".join(f"{n} {sh(c)}" for n, c in v.items()))      # noqa: E701
    print("\nformula", o["formula"])
    print("\nchange from the centroid, x100")
    for k, v in o.items():
        if k.startswith("change|") and k.split("|")[1:] in (["54E", "h1", "U1"], ["54E", "h2", "U2"], ["54E", "h1", "R"], ["54E", "h2", "R"], ["54E", "four heads", "R"], ["54E", "four heads", "U1"], ["54E", "four heads", "U2"], ["A1", "h1", "U1"], ["A1", "h2", "U2"]) or k.startswith("change|54E-A1|h"): print(f"{k[7:]:20s}", " ".join(f"{n} {sh(c)}" for n, c in v.items()))      # noqa: E701
    for q in ("snr|", "P2|", "control|standardised|54E|four", "control|centred, unit rows|54E|four"):
        print("\n" + q)
        for k, v in o.items():
            if k.startswith(q): print(f"{k[len(q):]:38s}", " ".join(f"{n} {sh(c) if isinstance(c, dict) else round(c, 2)}" for n, c in v.items()))      # noqa: E701
