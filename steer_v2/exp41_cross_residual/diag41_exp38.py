"""Experiment 41 section 4 (no new compute): does the Exp38 inversion come from subtracting MORE unique information at unique-heavy
preferences? Reads the Exp38 eval JSONs (final weights, 15-point grid + centroid; held-out and test).

Per arm, seed and preference: accessibility (full linear probe) of deformation (M1) / texture (M2) and shape from h_k, r_k, P_k(r_k),
e_k = h_k - P_k(r_k) and u_k. Derived:
  removed_k(lam) = acc(unique | h_k) - acc(unique | e_k)      unique information removed by the subtraction
  shape_left_k   = acc(shape | e_k)                           shared information left
  pred_unique_k  = acc(unique | P_k(r_k))                     unique information in the predicted (subtracted) component
Prespecified reading (written before running): the mechanism is SUPPORTED for modality k if removed_k increases with lambda_Uk
(Spearman >= 0.5 over the 15 points, mean of seeds, >= 2/3 seeds) AND removed_k(own vertex) - removed_k(centroid) is at least half
of the head-level inversion acc(u_k @ C) - acc(u_k @ own vertex); REJECTED if removed_k does not increase with lambda_Uk.
    python3 steer_v2/exp41_cross_residual/diag41_exp38.py --eval <exp38 eval dir> --out <md>
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

ARMS = ("immediate", "delayed", "progressive")
F = {1: "U1", 2: "U2"}


def key(l):
    return "(" + ",".join(f"{x:.3f}" for x in l) + ")"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", required=True); ap.add_argument("--out", required=True); ap.add_argument("--split", default="heldout")
    a = ap.parse_args()
    lines = [f"# Exp41 section 4 -- Exp38 subtraction of unique information vs preference ({a.split}, final weights)", "",
             "removed = acc(unique | h_k) - acc(unique | e_k); inversion = acc(u_k @ C) - acc(u_k @ own vertex). Mean ± sd over seeds.", ""]
    verdict = {}
    for arm in ARMS:
        runs = sorted(glob.glob(os.path.join(a.eval, f"exp38_cond_{arm}_s*__final.json")))
        if not runs:
            continue
        R = [json.load(open(f)) for f in runs]
        for k in (1, 2):
            f = F[k]; lamidx = k
            per_seed = []
            for r in R:
                rows = []
                for kk, p in r["points"].items():
                    lam = p["lam"]; acc = lambda rep, fac: 100 * p["acc"][f"{rep}|{fac}"][a.split]   # noqa: E731
                    rows.append(dict(lam=lam, h=acc(f"h{k}", f), e=acc(f"e{k}", f), P=acc(f"P{k}", f), r=acc(f"r{k}", f), u=acc(f"u{k}", f),
                                     shape_e=acc(f"e{k}", "R"), shape_h=acc(f"h{k}", "R")))
                per_seed.append(rows)
            def at(rows, lam):
                return next(x for x in rows if np.allclose(x["lam"], lam, atol=1e-3))
            own = [0.0, 0.0, 0.0]; own[lamidx] = 1.0; C = [1 / 3] * 3
            rho = [spearmanr([x["lam"][lamidx] for x in rows if len(x) and abs(sum(x["lam"]) - 1) < 1e-6], [x["h"] - x["e"] for x in rows])[0] for rows in per_seed]
            rem_own = [at(rows, own)["h"] - at(rows, own)["e"] for rows in per_seed]; rem_c = [at(rows, C)["h"] - at(rows, C)["e"] for rows in per_seed]
            inv = [at(rows, C)["u"] - at(rows, own)["u"] for rows in per_seed]
            dd = np.array(rem_own) - np.array(rem_c)
            sup = (np.mean(rho) >= 0.5 and sum(r_ >= 0.5 for r_ in rho) >= 2) and np.mean(dd) >= 0.5 * np.mean(inv)
            rej = np.mean(rho) < 0.0 or sum(r_ < 0 for r_ in rho) >= 2
            verdict[f"{arm}|m{k}"] = "SUPPORTED" if sup else ("REJECTED" if rej else "INCONCLUSIVE")
            ms = lambda v: f"{np.mean(v):+.1f} ± {np.std(v, ddof=1):.1f}"                          # noqa: E731
            lines.append(f"## {arm} -- modality {k} ({'deformation' if k == 1 else 'texture'})")
            lines.append("| point | unique: h | r | P(r) | e | u | removed (h - e) | shape: h | e |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for name, lam in (("R", [1, 0, 0]), ("U1", [0, 1, 0]), ("U2", [0, 0, 1]), ("C", C)):
                v = [at(rows, lam) for rows in per_seed]
                g = lambda kk: f"{np.mean([x[kk] for x in v]):.1f}"                               # noqa: E731
                lines.append(f"| {name} | {g('h')} | {g('r')} | {g('P')} | {g('e')} | {g('u')} | {np.mean([x['h'] - x['e'] for x in v]):+.1f} | {g('shape_h')} | {g('shape_e')} |")
            lines += ["", f"Spearman(removed, lambda_U{k}) per seed {[round(x, 2) for x in rho]}; removed own - centroid {ms(dd)}; "
                      f"head inversion (u @ C - u @ own) {ms(inv)} -> **{verdict[f'{arm}|m{k}']}**", ""]
    lines += ["## Verdicts", ""] + [f"- {k}: {v}" for k, v in verdict.items()]
    open(a.out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines[-len(verdict) - 1:]))


if __name__ == "__main__":
    main()
