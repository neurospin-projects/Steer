"""Exp67 checks made after seeing the results (NOT prespecified): order of the genres along the R-U2 edge; AUROC and F1; size of the genre-specific effect; cost of one preference per genre.   python3 posthoc67.py -> tables/posthoc.md"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

import probe67 as P

H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs", "exp67", "eval", "B"); J = json.load(open(os.path.join(H, "tables", "exp67.json"))); PF = J["prefs"]; C = J["classes"]; rg = {k: np.array(v) for k, v in J["raw_modalities"].items()}; ADV = rg["poster"] - rg["plot"]; S = (42, 43, 44); ix = lambda p: int(np.abs(np.array(PF) - np.array(p)).sum(1).argmin()); FR = {"100 %": (1.0,), "5-10 %": (.05, .10)}; f = lambda v: f"{np.mean(v):+.2f} ({', '.join(f'{x:+.2f}' for x in v)})"      # noqa: E731
L = ["# Exp67: checks made after seeing the results (not prespecified)", "", "Seeds 42, 43, 44 in brackets.", ""]; rng = np.random.default_rng(0)
for m in ("A1", "54E"):
    for fr, bud in FR.items():
        q = J["res"][f"{m}|{fr}"]; el = q["eligible"]; T = np.array(q["test"]); x = T[:, ix((.75, 0, .25))] - T[:, ix((.25, 0, .75))]; o = [spearmanr(x[s][el], ADV[el])[0] for s in range(3)]; r = spearmanr(x.mean(0)[el], ADV[el])[0]; null = [spearmanr(rng.permutation(x.mean(0)[el]), ADV[el])[0] for _ in range(5000)]; pv = (1 + np.sum(np.abs(null) >= abs(r))) / 5001; hi, lo = [t for t in el if ADV[t] > 5], [t for t in el if ADV[t] < -5]
        Z = T[:, :, el] - T[:, :, el].mean(1, keepdims=True); mn = Z.mean(2, keepdims=True); I = Z - mn; c = lambda A: max(np.mean([(A[a] * A[b]).mean() for a, b in ((0, 1), (0, 2), (1, 2))]), 0); sel = np.array(q["strategies"]["v1"]); n = len({tuple(i["v1"]) for i in q["info"].values()})      # noqa: E731,E702
        L += [f"**{m}, {fr}**", "", f"- AP at (R .75, U2 .25) minus AP at (R .25, U2 .75), rank correlation with the poster-minus-plot advantage: {f(o)}; seeds averaged {r:+.2f}, permutation p = {pv:.3f}. Poster genres ({len(hi)}): {f(x[:, hi].mean(1))} points; plot genres ({len(lo)}): {f(x[:, lo].mean(1))}.", f"- Reproducible effect of the preference between seeds: {np.sqrt(c(mn)):.2f} points SD common to all genres, {np.sqrt(c(I)):.2f} specific to the genre.", f"- One preference per genre uses {n} different preferences = {n} encoder passes per film instead of 1."]
        for key, nm in (("test_auc", "AUROC"), ("test_f1", "F1, threshold from the selection scores")):
            G = np.array([np.mean([[g[key][(g["row_rep"] == "enc") & np.isclose(g["row_frac"], b) & (g["row_pref"] == p)].mean(0) for p in range(16)] for b in bud], 0) for g in (np.load(os.path.join(X, f"{m}@{s}.npz")) for s in S)]); from regional67 import consensus as K; gain, own = np.zeros(3), np.zeros(3)      # noqa: E702
            for a in range(3):
                o_ = [s for s in range(3) if s != a]; V = np.array(q["sel"]); pk = [ix(K({s: {tuple(p): V[s, i, t] for i, p in enumerate(PF)} for s in o_}, [tuple(p) for p in PF], o_)[0]) for t in range(23)]; gain[a] = np.mean([G[a, pk[t], t] - G[a, -1, t] for t in el]); own[a] = np.mean([G[a, pk[t], t] - np.mean([G[a, pk[u], t] for u in el if u != t]) for t in el])
            L.append(f"- {nm}: selected minus centroid {f(gain)}; own preference minus those of the other genres {f(own)}.")
        L.append("")
open(os.path.join(H, "tables", "posthoc.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L[4:]))
