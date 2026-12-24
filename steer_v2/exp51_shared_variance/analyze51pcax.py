"""Adaptive PCA on the four heads, after linear or nonlinear removal: tables and prespecified reading (EXP51PCAX_protocol_*.md).      python3 steer_v2/exp51_shared_variance/analyze51pcax.py"""
import argparse
import json
import os

JZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default="")
ap.add_argument("--sources", nargs="+", default=["linear5", "kernel5", "gaussbal", "combobal"]); a = ap.parse_args(); J = lambda *f: json.load(open(os.path.join(*f))); pt = lambda n: J(a.dir, "eval", n + ".json")["points"]["C"]["0"]      # noqa: E731
FAC = {"r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2", "h1": "U1", "h2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); TT = ("heldout", "test")
T = {"linear5": "B-linear strong (Exp51PCA)", "kernel5": "B-nonlinear, Gaussian weight 5", "gaussbal": "balanced A: Gaussian", "combobal": "balanced B: Gaussian + polynomial"}; new = lambda c, w: f"exp51_pca4{a.tag}_{c}_{w}_s42"      # noqa: E731
SAVED = {"linear5": "exp51_full_linear5_s42", "kernel5": "exp51_kern_kernel5_s42", "gaussbal": "exp51_bal_gaussbal_s42", "combobal": "exp51_bal_combobal_s42"}; CC = a.sources; assert CC[0] == "linear5"
RUN = {(c, w): new(c, x) for c in a.sources for w, x in (("before", "full"), ("after", "adaptive"))}
E = {e: pt(n) for e, n in RUN.items()} | {(c, "saved"): pt(SAVED[c]) for c in CC}; X = J(a.dir, "eval", f"EXP51PCA4_escape{a.tag}.json")["runs"]; PC = {c: J(a.ck, RUN[c, "after"], "config.json")["pca"] for c in CC}
g = lambda e, r, f, k, t="heldout": 100 * E[e]["probes"][f"{r}|{f}|{k}"][t]; ff = lambda z: " / ".join(f"{v:.1f}" for v in z) if z else "-"; pr = lambda e, r, f: ff([g(e, r, f, k) for k in KK]) + " [" + ff([g(e, r, f, k, "test") for k in KK]) + "]"      # noqa: E731
L = ["# EXP51 adaptive PCA on the four heads: tables, seed 42", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10. Nothing is trained.", "", "- **before:** all 128 components, in PCA coordinates (the same function as the source model; standardised probes then treat before and after alike). **as saved:** original coordinates.", "- **after:** adaptive PCA (common basis for r1 and r2; own basis for u1 and for u2).", "", "## Components", "", "| source | r1, r2: k | variance kept r1 / r2 (%) | u1: k | kept (%) | u2: k | kept (%) | k for 90 / 95 / 99 / 99.9 %: shared; u1; u2 |", "|---" * 8 + "|"]
L += [f"| {T[c]} | **{p['k']}** | {100 * p['retained']['r1']:.2f} / {100 * p['retained']['r2']:.2f} | **{p['u1']['k']}** | {100 * p['u1']['retained']:.2f} | **{p['u2']['k']}** | {100 * p['u2']['retained']:.2f} | " + "; ".join(" / ".join(str(q["k_at"][t]) for t in ("0.9", "0.95", "0.99", "0.999")) for q in (p, p["u1"], p["u2"])) + " |" for c, p in PC.items()]
for ttl, rs in (("Shared heads", ("r1", "r2")), ("Unique heads", ("u1", "u2"))):
    L += ["", f"## {ttl}", "", "| source | stage | " + " | ".join(f"{NAME[f]} <- {r}" for r in rs for f in ("R", FAC[r])) + " |", "|---" * 6 + "|"] + [f"| {T[c]} | {w} | " + " | ".join(pr((c, s), r, f) for r in rs for f in ("R", FAC[r])) + " |" for c in CC for s, w in (("saved", "as saved"), ("before", "before"), ("after", "**after**"))]
R, V = {"pca": {c: {k: v for k, v in p.items() if k not in ("eigenvalues", "curve")} for c, p in PC.items()}}, {}; L += ["", "## Strongest leakage and prespecified verdicts", "", "Strongest leakage = highest accuracy of the unwanted factor over the whole head, its directions with variance of at least 1e-4 and those below, for each probe (held-out; [test] = the same three readings on the test set).", "", "| source | stage | head | whole head | variance >= 1e-4 | variance < 1e-4 (number) | strongest leakage | wanted factor (linear) | verdict |", "|---" * 9 + "|"]
for c in CC:
    for w in ("before", "after"):
        for r in ("r1", "r2", "u1", "u2"):
            un = r[0] == "u"; x, f, want = X[RUN[c, w]][r], "R" if un else FAC[r], FAC[r] if un else "R"; hi = {}
            for t in TT:
                part = {p: [100 * x["probes"][f"{p}|{f}|{k}"][t] for k in KK] for p in ("seen", "low") if f"{p}|{f}|linear" in x["probes"]}; hi[t] = [max([g((c, w), r, f, k, t)] + [v[i] for v in part.values()]) for i, k in enumerate(KK)]
                P_ = part if t == "heldout" else P_
            h = hi["heldout"]; V[c, w, r] = h; sh = g((c, w), r, want, "linear"); ref = V[c, "before", r]; st, sw = V["linear5", "before", r], g(("linear5", "before"), r, want, "linear")
            v = "reference" if w == "before" else ("at chance" if max(h) <= 12.5 else "near chance" if max(h) <= 20 else "partial" if h[0] - ref[0] <= -15 and h[1] - ref[1] <= -10 else "no sufficient reduction") + ("" if sh >= 97 else ", shape lost")
            if un:                                                   # rule of Exp51BAL: against the common start, B-linear strong
                v = "start" if (c, w) == ("linear5", "before") else ("near chance" if max(h) <= 20 else "reduced" if h[1] - st[1] <= -10 and h[0] - st[0] <= 3 else "no sufficient reduction") + ("" if sh - sw >= -3 else ", wanted factor lost")
            R[f"{c}|{w}|{r}"] = dict(whole=[g((c, w), r, f, k) for k in KK], parts=P_, highest=hi, wanted=sh, verdict=v); L.append(f"| {T[c]} | {w} | {r} ({NAME[f]}) | {ff(R[f'{c}|{w}|{r}']['whole'])} | {ff(P_.get('seen'))} | {ff(P_.get('low'))} ({x['directions_low']}) | **{ff(h)}** [{ff(hi['test'])}] | {sh:.1f} | {v} |")
L += ["", "## Main question: better than Exp51PCA?", "", "Difference with the Exp51PCA model in the strongest leakage (points, linear / MLP; negative = cleaner). A difference below 5 points is not interpreted (one seed).", "", "| source | r1 | r2 | both heads near chance, shape kept | reading |", "|---|---|---|---|---|"]
for c in CC:
    ok = all(R[f"{c}|after|{r}"]["verdict"] in ("at chance", "near chance") for r in ("r1", "r2")); D = {r: [x - y for x, y in zip(V[c, "after", r], V["linear5", "after", r])] for r in ("r1", "r2")}; R[f"{c}|success"] = ok; refok = R["linear5|success"]
    down, up = any(d <= -5 for q in D.values() for d in q), any(d >= 5 for q in D.values() for d in q); q = "reference" if c == "linear5" else ("cleaner in one head or probe, worse in another" if down and up else "improves on Exp51PCA" if down and ok >= refok else "worse than Exp51PCA" if up else "passes where Exp51PCA narrowly fails, but the difference is below 5 points" if ok and not refok else "no interpretable difference"); R[f"{c}|reading"] = q
    L.append(f"| {T[c]} | " + " | ".join(" / ".join(f"{d:+.1f}" for d in D[r]) for r in ("r1", "r2")) + f" | {'yes' if ok else 'no'} | {q} |")
L += ["", "## Effect of PCA on each head", "", "After minus before (points, linear / MLP): strongest leakage; wanted factor. PCA helps a head if the leakage falls by at least 5 points for one probe, rises by less than 5 for the other, and the wanted factor loses at most 3 (linear).", "", "| source | " + " | ".join(("r1", "r2", "u1", "u2")) + " | selective in all four heads |", "|---" * 6 + "|"]
for c in CC:
    q = []
    for r in ("r1", "r2", "u1", "u2"):
        d = [x - y for x, y in zip(V[c, "after", r], V[c, "before", r])]; w_ = [g((c, "after"), r, FAC[r] if r[0] == "u" else "R", k) - g((c, "before"), r, FAC[r] if r[0] == "u" else "R", k) for k in KK]; h_ = min(d) <= -5 and max(d) < 5 and w_[0] >= -3; R[f"{c}|pca_helps|{r}"] = h_; q.append(" / ".join(f"{z:+.1f}" for z in d) + "; " + " / ".join(f"{z:+.1f}" for z in w_) + (" **helps**" if h_ else " no"))
    s4 = R[f"{c}|success"] and all(R[f"{c}|after|{r}"]["verdict"] in ("near chance", "reduced") for r in ("u1", "u2")); R[f"{c}|four_heads"] = s4; L.append(f"| {T[c]} | " + " | ".join(q) + f" | {'yes' if s4 else 'no'} |")
L += ["", "## Critics, retrieval, geometry (held-out)", "", "| source | stage | AUC u1, r2 | AUC u2, r1 | matched R@1 / R@10 | same shape P@1 | effective rank r1 / r2 | mean cosine r1 / r2 |", "|---" * 8 + "|"]
for c in CC:
    for w in ("before", "after"):
        x = E[c, w]; q = x["retrieval"]["1to2"]; G = x["geometry"]; L.append(f"| {T[c]} | {w} | {x['dependence']['u1|r2']['auc']:.3f} | {x['dependence']['u2|r1']['auc']:.3f} | {100 * q['R1']:.1f} / {100 * q['R10']:.1f} | {100 * q['shapeP1']:.1f} | {G['r1']['erank']:.0f} / {G['r2']['erank']:.0f} | {G['r1']['mean_cos']:.2f} / {G['r2']['mean_cos']:.2f} |")
fr = max(abs(g((c, w), r, f, k, t) - g((c, "saved"), r, f, k, t)) for c in CC for w in ("before", "after") for r in ("h1", "h2") for f in ("R", FAC[r]) for k in KK for t in TT); R["unchanged_parts_max_probe_change"] = fr; L += ["", f"Largest probe change in the encoders, which PCA does not touch: {fr:.2f} points."]
old = pt("exp51_pca_adaptive_s42"); d_ = max(abs(100 * old["probes"][f"{r}|{f}|{k}"][t] - g(("linear5", "after"), r, f, k, t)) for r in ("r1", "r2") for f in ("R", FAC[r]) for k in KK for t in TT); R["difference_with_Exp51PCA"] = d_; L += ["", f"Shared heads of B-linear strong after PCA, against the published Exp51PCA evaluation: largest probe difference {d_:.2f} points."]
open(os.path.join(a.dir, f"EXP51PCA4_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, f"EXP51PCA4_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L))
