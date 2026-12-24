"""Adaptive PCA after nonlinear removal: tables and prespecified reading (EXP51PCAX_protocol_*.md).      python3 steer_v2/exp51_shared_variance/analyze51pcax.py"""
import argparse
import json
import os

JZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default="")
ap.add_argument("--sources", nargs="+", default=["kernel5", "gaussbal", "combobal"]); a = ap.parse_args(); J = lambda *f: json.load(open(os.path.join(*f))); pt = lambda n: J(a.dir, "eval", n + ".json")["points"]["C"]["0"]      # noqa: E731
FAC = {"r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2", "h1": "U1", "h2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); TT = ("heldout", "test")
T = {"linear5": "B-linear strong (Exp51PCA)", "kernel5": "B-nonlinear, Gaussian weight 5", "gaussbal": "balanced A: Gaussian", "combobal": "balanced B: Gaussian + polynomial"}; new = lambda c, w: f"exp51_pcax{a.tag}_{c}_{w}_s42"      # noqa: E731
SAVED = {"linear5": "exp51_full_linear5_s42", "kernel5": "exp51_kern_kernel5_s42", "gaussbal": "exp51_bal_gaussbal_s42", "combobal": "exp51_bal_combobal_s42"}; CC = ["linear5", *a.sources]
RUN = {("linear5", "before"): "exp51_pca_cont128_s42_at0", ("linear5", "after"): "exp51_pca_adaptive_s42"} | {(c, w): new(c, x) for c in a.sources for w, x in (("before", "full"), ("after", "adaptive"))}
E = {e: pt(n) for e, n in RUN.items()} | {(c, "saved"): pt(SAVED[c]) for c in CC}; X = J(a.dir, "eval", "EXP51PCA_escape.json")["runs"] | J(a.dir, "eval", f"EXP51PCAX_escape{a.tag}.json")["runs"]; PC = {c: J(a.ck, RUN[c, "after"], "config.json")["pca"] for c in CC}
g = lambda e, r, f, k, t="heldout": 100 * E[e]["probes"][f"{r}|{f}|{k}"][t]; ff = lambda z: " / ".join(f"{v:.1f}" for v in z) if z else "-"; pr = lambda e, r, f: ff([g(e, r, f, k) for k in KK]) + " [" + ff([g(e, r, f, k, "test") for k in KK]) + "]"      # noqa: E731
L = ["# EXP51 adaptive PCA after nonlinear removal: tables, seed 42", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10. Nothing is trained.", "", "- **before:** all 128 components, in PCA coordinates (the same function as the source model; standardised probes then treat before and after alike). **as saved:** original coordinates.", "- **after:** adaptive PCA.", "", "## Components", "", "| source | components k | variance kept r1 / r2 (%) | k for 90 / 95 / 99 / 99.9 / 99.99 % |", "|---|---|---|---|"]
L += [f"| {T[c]} | **{p['k']}** | {100 * p['retained']['r1']:.2f} / {100 * p['retained']['r2']:.2f} | " + " / ".join(str(p["k_at"][t]) for t in ("0.9", "0.95", "0.99", "0.999", "0.9999")) + " |" for c, p in PC.items()]
for ttl, rs in (("Shared heads", ("r1", "r2")), ("Unique heads (unchanged by PCA)", ("u1", "u2"))):
    L += ["", f"## {ttl}", "", "| source | stage | " + " | ".join(f"{NAME[f]} <- {r}" for r in rs for f in ("R", FAC[r])) + " |", "|---" * 6 + "|"] + [f"| {T[c]} | {w} | " + " | ".join(pr((c, s), r, f) for r in rs for f in ("R", FAC[r])) + " |" for c in CC for s, w in (("saved", "as saved"), ("before", "before"), ("after", "**after**"))]
R, V = {"pca": {c: {k: v for k, v in p.items() if k not in ("eigenvalues", "curve")} for c, p in PC.items()}}, {}; L += ["", "## Strongest leakage and prespecified verdicts", "", "Strongest leakage = highest accuracy of the unwanted factor over the whole head, its directions with variance of at least 1e-4 and those below, for each probe (held-out; [test] = the same three readings on the test set).", "", "| source | stage | head | whole head | variance >= 1e-4 | variance < 1e-4 (number) | strongest leakage | shape (linear) | verdict |", "|---" * 9 + "|"]
for c in CC:
    for w in ("before", "after"):
        for r in ("r1", "r2"):
            x, f = X[RUN[c, w]][r], FAC[r]; hi = {}
            for t in TT:
                part = {p: [100 * x["probes"][f"{p}|{f}|{k}"][t] for k in KK] for p in ("seen", "low") if f"{p}|{f}|linear" in x["probes"]}; hi[t] = [max([g((c, w), r, f, k, t)] + [v[i] for v in part.values()]) for i, k in enumerate(KK)]
                P_ = part if t == "heldout" else P_
            h = hi["heldout"]; V[c, w, r] = h; sh = g((c, w), r, "R", "linear"); ref = V[c, "before", r]
            v = "reference" if w == "before" else ("at chance" if max(h) <= 12.5 else "near chance" if max(h) <= 20 else "partial" if h[0] - ref[0] <= -15 and h[1] - ref[1] <= -10 else "no sufficient reduction") + ("" if sh >= 97 else ", shape lost")
            R[f"{c}|{w}|{r}"] = dict(whole=[g((c, w), r, f, k) for k in KK], parts=P_, highest=hi, shape=sh, verdict=v); L.append(f"| {T[c]} | {w} | {r} ({NAME[f]}) | {ff(R[f'{c}|{w}|{r}']['whole'])} | {ff(P_.get('seen'))} | {ff(P_.get('low'))} ({x['directions_low']}) | **{ff(h)}** [{ff(hi['test'])}] | {sh:.1f} | {v} |")
L += ["", "## Main question: better than Exp51PCA?", "", "Difference with the Exp51PCA model in the strongest leakage (points, linear / MLP; negative = cleaner). A difference below 5 points is not interpreted (one seed).", "", "| source | r1 | r2 | both heads near chance, shape kept | reading |", "|---|---|---|---|---|"]
for c in CC:
    ok = all(R[f"{c}|after|{r}"]["verdict"] in ("at chance", "near chance") for r in ("r1", "r2")); D = {r: [x - y for x, y in zip(V[c, "after", r], V["linear5", "after", r])] for r in ("r1", "r2")}; R[f"{c}|success"] = ok; refok = R["linear5|success"]
    down, up = any(d <= -5 for q in D.values() for d in q), any(d >= 5 for q in D.values() for d in q); q = "reference" if c == "linear5" else ("cleaner in one head or probe, worse in another" if down and up else "improves on Exp51PCA" if down and ok >= refok else "worse than Exp51PCA" if up else "passes where Exp51PCA narrowly fails, but the difference is below 5 points" if ok and not refok else "no interpretable difference"); R[f"{c}|reading"] = q
    L.append(f"| {T[c]} | " + " | ".join(" / ".join(f"{d:+.1f}" for d in D[r]) for r in ("r1", "r2")) + f" | {'yes' if ok else 'no'} | {q} |")
L += ["", "## Critics, retrieval, geometry (held-out)", "", "| source | stage | AUC u1, r2 | AUC u2, r1 | matched R@1 / R@10 | same shape P@1 | effective rank r1 / r2 | mean cosine r1 / r2 |", "|---" * 8 + "|"]
for c in CC:
    for w in ("before", "after"):
        x = E[c, w]; q = x["retrieval"]["1to2"]; G = x["geometry"]; L.append(f"| {T[c]} | {w} | {x['dependence']['u1|r2']['auc']:.3f} | {x['dependence']['u2|r1']['auc']:.3f} | {100 * q['R1']:.1f} / {100 * q['R10']:.1f} | {100 * q['shapeP1']:.1f} | {G['r1']['erank']:.0f} / {G['r2']['erank']:.0f} | {G['r1']['mean_cos']:.2f} / {G['r2']['mean_cos']:.2f} |")
fr = max(abs(g((c, w), r, f, k, t) - g((c, "saved"), r, f, k, t)) for c in CC for w in ("before", "after") for r in ("h1", "h2", "u1", "u2") for f in ("R", FAC[r]) for k in KK for t in TT); R["unchanged_parts_max_probe_change"] = fr; L += ["", f"Largest probe change in the encoders and unique heads, which PCA does not touch: {fr:.2f} points."]
open(os.path.join(a.dir, f"EXP51PCAX_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, f"EXP51PCAX_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L))
