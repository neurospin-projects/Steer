"""Exp29 verification (Phase 1, item 1): independent recomputation of seven response metrics from the RAW probe rows of
the simplex_diagnostics JSONs (no code shared with analyze_exp28 / analyze_exp29), for A1-A4 and C1, the four primary
measures, every seed; then the ORIGINAL Exp29 decision rules re-evaluated (unpaired seed bootstrap, as prespecified) and,
additionally, seed-paired differences (same training seed in both arms).

Metrics (held-out 3000; mean over the 10 one-shot draws for k = 1):
  M1 preferred accuracy      acc(own vertex)
  M2 adapter contribution    acc(own) - acc(adapters off)
  M3 centroid response       acc(own) - acc(centroid)
  M4 strict selectivity      acc(own) - max(acc(other vertex a), acc(other vertex b))      [= Exp29 "selectivity"]
  M5 maximum vertex contrast acc(own) - min(acc(other vertex a), acc(other vertex b))
  M6 full simplex range      max - min over every evaluated PREFERENCE point (22 points; adapters off excluded)
  M7 monotonicity            mean Spearman(acc, lambda_f) over 3 paths into the own vertex -- the ratio path
                             (lambda_f = 0, .25, .5, .75, 1, others equal) and the two edges -- and the largest drop
                             between consecutive path points
Structural note checked here: with mix(lambda) = M1 (l_R, l_U1), M2 (l_R, l_U2), the U2 vertex gives M1 the coefficients
(0, 0) and the U1 vertex gives M2 (0, 0), i.e. exactly adapters off for that modality.

    python3 steer_v2/exp29_steer_v2_ablations/verify_metrics.py --dir <diagnostics> --out <dir>
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr

ARMS = {"A1": "exp29_cond_unifull_uniform", "A2": "exp27_cond_d9600unifull", "A3": "exp29_cond_unifullexcl_uniform",
        "A4": "exp27_cond_d9600unifullexcl", "C1": "exp29_cond_unifullexcl_club0"}
MEAS = [("R1", "m1", "R", 1, 0, 5, 3), ("R2", "m2", "R", 1, 0, 5, 3), ("U1", "m1", "U1", 0, 1, 3, 2), ("U2", "m2", "U2", 0, 2, 3, 2)]
VX = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
key = lambda l: "(" + ",".join(f"{x:.3f}" for x in l) + ")"   # noqa: E731
RNG = np.random.default_rng(1)


def acc(r, point, rep, fac, k):
    rows = [x["heldout"] for x in r["acc"][point] if x["rep"] == rep and x["factor"] == fac and x["k"] == k]
    assert rows and (k == 0 and len(rows) == 1 or k == 1 and len(rows) == 10), (point, rep, fac, k, len(rows))
    return 100 * float(np.mean(rows))


def metrics(r, rep, fac, k, fi):
    own = acc(r, key(VX[fi]), rep, fac, k)
    others = [acc(r, key(VX[j]), rep, fac, k) for j in range(3) if j != fi]
    prefs = [p for p, v in r["points"].items() if v["kind"] == "pref"]
    vals = [acc(r, p, rep, fac, k) for p in prefs]
    ts = (0.0, 0.25, 0.5, 0.75, 1.0)
    paths = [[tuple(t if g == fi else (1 - t) / 2 for g in range(3)) for t in ts]]
    for j in (j for j in range(3) if j != fi):
        paths.append([tuple(t if g == fi else (1 - t if g == j else 0.0) for g in range(3)) for t in ts])
    rho, drop = [], 0.0
    for pth in paths:
        y = [acc(r, key(l), rep, fac, k) for l in pth]
        rho.append(spearmanr(ts, y).correlation)
        drop = max(drop, max(y[i] - y[i + 1] for i in range(4)))
    return dict(M1=own, M2=own - acc(r, "adapter_off", rep, fac, k), M3=own - acc(r, key((1 / 3,) * 3), rep, fac, k),
                M4=own - max(others), M5=own - min(others), M6=max(vals) - min(vals), M7_rho=float(np.mean(rho)), M7_drop=drop,
                inactive_vertex_eq_off=abs(others[[j for j in range(3) if j != fi].index({"m1": 2, "m2": 1}[rep])] - acc(r, "adapter_off", rep, fac, k)) < 1e-9)


def boot(a, b, paired=False):
    a, b = np.asarray(a), np.asarray(b)
    if paired:
        d = a - b
        bs = [RNG.choice(d, len(d)).mean() for _ in range(4000)]
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), d
    bs = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(4000)]
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = {f: {s: metrics_all(json.load(open(os.path.join(a.dir, f"{p}_s{s}_cwes.json")))) for s in (42, 43, 44)} for f, p in ARMS.items()}
    L = ["# EXP29 verification — the seven response metrics recomputed independently from raw probe rows", "",
         "Held-out 3000; one-shot = mean of draws 42–51. Seed values s42 / s43 / s44, then mean (sd).", ""]
    eq = all(S[f][s][m[0]]["inactive_vertex_eq_off"] for f in S for s in S[f] for m in MEAS)
    L += [f"- Structural check: for every arm, seed and measure, accuracy at the modality's inactive vertex (U2 vertex for M1, U1 vertex for M2) equals adapters off exactly: **{eq}**", ""]
    for f in S:
        L += [f"## {f} ({ARMS[f]})", "", "| measure | M1 preferred | M2 adapter contribution | M3 centroid response | M4 strict selectivity | M5 max vertex contrast | M6 simplex range | M7 Spearman / max drop | M4 binding vertex |",
              "|---|---|---|---|---|---|---|---|---|"]
        for nm, rep, fac, k, fi, tol, otol in MEAS:
            row = []
            for mk in ("M1", "M2", "M3", "M4", "M5", "M6"):
                v = [S[f][s][nm][mk] for s in (42, 43, 44)]
                row.append(" / ".join(f"{x:.1f}" for x in v) + f" → {np.mean(v):.1f} ({np.std(v, ddof=1):.1f})")
            rr = np.mean([S[f][s][nm]["M7_rho"] for s in (42, 43, 44)]); dd = np.mean([S[f][s][nm]["M7_drop"] for s in (42, 43, 44)])
            bind = ["inactive (= off)" if np.isclose(S[f][s][nm]["M4"], S[f][s][nm]["M2"]) else "active other" for s in (42, 43, 44)]
            L.append(f"| {nm} | " + " | ".join(row) + f" | {rr:+.2f} / {dd:.1f} | {', '.join(bind)} |")
        L.append("")
    # original decision rules (unpaired bootstrap, as prespecified) + paired differences
    L += ["## Original Exp29 decision rules re-evaluated (M4 = selectivity, M1 = own; unpaired seed bootstrap as prespecified) and paired seed differences", ""]
    for X, Y in (("A4", "A3"), ("A2", "A1"), ("A3", "A1"), ("A4", "A2"), ("C1", "A4")):
        L += [f"### {X} vs {Y}", "", "| measure | Δ M1 own (unpaired CI) | Δ M4 selectivity (unpaired CI) | Δ M4 paired per seed | Δ M4 paired CI |", "|---|---|---|---|---|"]
        gain, own_ok, equiv, drop = 0, True, True, 0
        for nm, rep, fac, k, fi, tol, otol in MEAS:
            xo = [S[X][s][nm]["M1"] for s in (42, 43, 44)]; yo = [S[Y][s][nm]["M1"] for s in (42, 43, 44)]
            xs = [S[X][s][nm]["M4"] for s in (42, 43, 44)]; ys = [S[Y][s][nm]["M4"] for s in (42, 43, 44)]
            do = boot(xo, yo); ds = boot(xs, ys); dp = boot(xs, ys, paired=True)
            gain += ds[0] >= tol and ds[1] > 0
            own_ok = own_ok and do[0] >= -otol
            equiv = equiv and (np.mean(yo) <= np.mean(xo) + otol or True) and (np.mean(yo) >= np.mean(xo) - otol) and (np.mean(ys) >= np.mean(xs) - tol)
            drop += ds[0] <= -tol and ds[2] < 0
            L.append(f"| {nm} | {do[0]:+.1f} [{do[1]:+.1f}, {do[2]:+.1f}] | {ds[0]:+.1f} [{ds[1]:+.1f}, {ds[2]:+.1f}] | {', '.join(f'{x:+.1f}' for x in dp[3])} | [{dp[1]:+.1f}, {dp[2]:+.1f}] |")
        if (X, Y) in (("A4", "A3"), ("A2", "A1")):
            rem = all(np.mean([S[Y][s][m[0]]["M1"] for s in (42, 43, 44)]) >= np.mean([S[X][s][m[0]]["M1"] for s in (42, 43, 44)]) - m[6]
                      and np.mean([S[Y][s][m[0]]["M4"] for s in (42, 43, 44)]) >= np.mean([S[X][s][m[0]]["M4"] for s in (42, 43, 44)]) - m[5] for m in MEAS)
            v = "NECESSARY" if gain >= 2 and own_ok else "REMOVABLE" if rem else "MIXED"
            L += ["", f"- **Preference weighting ({X} vs {Y}): selectivity gains {gain}/4, own quality {'kept' if own_ok else 'NOT kept'} → {v}**", ""]
        elif (X, Y) == ("C1", "A4"):
            L += ["", f"- **CLUB: selectivity drops without CLUB in {drop}/4 measures** (the unwanted-head part of the rule is unchanged: it does not use M4)", ""]
        else:
            L += ["", f"- {X} vs {Y}: selectivity gains {gain}/4, own quality {'kept' if own_ok else 'NOT kept'}", ""]
    open(os.path.join(a.out, "EXP29_verification_metrics_recomputed.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def metrics_all(r):
    return {nm: metrics(r, rep, fac, k, fi) for nm, rep, fac, k, fi, tol, otol in MEAS}


if __name__ == "__main__":
    main()
