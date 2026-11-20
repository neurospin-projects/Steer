#!/usr/bin/env python3
"""Analyse the semantic-steering probe: do the preference axes mean what they claim?

Reads the per-(arm, seed) JSONs written by semantic_steering_probe.py and reports

  * the 3x3 Spearman matrix rho(lambda_j, accuracy_i) per arm, per seed;
  * the three DIAGONAL correlations, which are the primary quantities;
  * vertex specialisation G_f = A_f(own vertex) - mean A_f(other two vertices);
  * the paired full - lora_only differences, seed by seed.

COMPOSITIONAL CAVEAT, which applies to every off-diagonal cell. The three
coordinates sum to 1, so raising one necessarily lowers the mean of the others:
cov(lambda_i, lambda_j) < 0 by construction for i != j. A negative off-diagonal
correlation is therefore the DEFAULT expectation under any monotone relation
between a coordinate and its own factor, and is not evidence that one preference
suppresses another factor. Only the diagonal is interpretable on its own, and the
useful comparison is diagonal vs off-diagonal WITHIN a row.

    python3 pareto_ssl/trifeature/semantic_steering_analyze.py reprobe_<date>_semantic_steering
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ARMS = ("neither", "loss_only", "lora_only", "full")
LABELS = {"neither": "Neither", "loss_only": "Loss-only",
          "lora_only": "LoRA-only", "full": "Full STEER"}
# probe task -> (ground-truth factor name, index of the preference coordinate that is
# supposed to control it)
FACTORS = (("share", "Shape", 0), ("unique1", "Deformation", 1), ("unique2", "Texture", 2))
VERTICES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def load(out_dir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "*_s4?.json"))):
        d = json.load(open(f))
        runs.setdefault(d["arm"], {})[int(d["seed"])] = d
    return runs


def _vertex_idx(prefs):
    idx = []
    for v in VERTICES:
        j = next((k for k, p in enumerate(prefs)
                  if max(abs(a - b) for a, b in zip(p, v)) < 1e-9), None)
        if j is None:
            raise ValueError(f"vertex {v} is not in the preference grid")
        idx.append(j)
    return idx


def per_seed(d, field):
    """3x3 Spearman matrix, the 3 diagonal values and the 3 vertex gaps, one seed."""
    prefs = np.array(d["preferences"], float)
    acc = {t: np.array(d[field][t], float) for t, _, _ in FACTORS}
    rho = np.full((3, 3), np.nan)
    for i, (t, _, _) in enumerate(FACTORS):
        a = acc[t]
        if np.ptp(a) == 0:               # lambda-blind arm: constant, rho undefined
            continue
        for j in range(3):
            rho[i, j] = stats.spearmanr(prefs[:, j], a).statistic
    vi = _vertex_idx(prefs)
    gaps = []
    for i, (t, _, c) in enumerate(FACTORS):
        a = acc[t]
        others = [vi[k] for k in range(3) if k != c]
        gaps.append(float(a[vi[c]] - np.mean(a[others])))
    return rho, np.array([rho[i, c] for i, (_, _, c) in enumerate(FACTORS)]), np.array(gaps)


def fmt(m, s, w=16):
    return f"{m:+.3f} +- {s:.3f}".rjust(w)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--field", default="acc_k1",
                    help="acc_k<N>, the probe budget to analyse. acc_k0 is the "
                         "full-train probe and SATURATES at 1.000 on all three factors "
                         "at every preference, so it has no dynamic range and cannot "
                         "show steering; it is the evidence that the information is "
                         "present everywhere, not a measurement of steering. The "
                         "few-shot budgets are the ones that can move.")
    args = ap.parse_args()

    runs = load(args.out_dir)
    if not runs:
        sys.exit(f"no results in {args.out_dir}")
    summary = {"field": args.field, "arms": {}}

    print(f"\n{'='*78}\nSANITY: encoder conditioning and lambda-invariance of the blocks\n{'='*78}")
    print(f"  {'arm':<12}{'seed':>5}{'sites':>10}{'max block drift across the 15 preferences':>46}")
    for arm in ARMS:
        for seed, d in sorted(runs.get(arm, {}).items()):
            drift = max(d["block_drift"].values())
            sites = str(d["decomp_R_sites"])
            flag = "  <- exactly 0, as required" if (not d["enc_cond"] and drift == 0) else ""
            print(f"  {arm:<12}{seed:>5}{sites:>10}{drift:>46.3e}{flag}")
    d0 = next(iter(next(iter(runs.values())).values()))
    print(f"\n  block dims (constant across preferences): {d0['block_dim']}")
    print(f"  probe sizes: train {d0['n_train']}  eval({d0['eval_split']}) {d0['n_eval']}")
    print(f"  preferences evaluated: {len(d0['preferences'])}")

    for arm in ARMS:
        if arm not in runs:
            continue
        seeds = sorted(runs[arm])
        R = {s: per_seed(runs[arm][s], args.field) for s in seeds}
        blind = not runs[arm][seeds[0]]["enc_cond"]
        head = f"{LABELS[arm]}  ({len(seeds)} seeds)" + ("   [NULL CONTROL: lambda-blind encoder]" if blind else "")
        print(f"\n{'='*78}\n{head}\n{'='*78}")
        if blind:
            d = runs[arm][seeds[0]]
            print("  the encoder ignores lambda_enc, so accuracy is ONE constant repeated")
            print("  15 times; correlations are undefined and are not reported.")
            for t, fac, _ in FACTORS:
                vals = [np.array(runs[arm][s][args.field][t], float) for s in seeds]
                print(f"    {fac:<12} const per seed: "
                      + "  ".join(f"{v[0]:.4f}" for v in vals)
                      + f"   (within-seed ptp {max(np.ptp(v) for v in vals):.1e})")
            summary["arms"][arm] = {"blind": True,
                                    "constant": {t: [float(runs[arm][s][args.field][t][0])
                                                     for s in seeds] for t, _, _ in FACTORS}}
            continue

        sat = [fac for i, (t, fac, _) in enumerate(FACTORS)
               if all(np.ptp(np.array(runs[arm][s][args.field][t])) == 0 for s in seeds)]
        if sat:
            lvl = {f: float(np.mean([runs[arm][s][args.field][t][0] for s in seeds]))
                   for (t, f, _) in FACTORS if f in sat}
            print("\n  SATURATED (identical at all 15 preferences, rho undefined): "
                  + ", ".join(f"{f} = {v:.4f}" for f, v in lvl.items()))

        print("\n  diagonal Spearman rho, per seed")
        print(f"    {'factor':<14}" + "".join(f"{'s'+str(s):>9}" for s in seeds)
              + f"{'mean':>10}{'sd':>8}{'>0':>6}")
        diag_tab = {}
        for i, (t, fac, c) in enumerate(FACTORS):
            v = np.array([R[s][1][i] for s in seeds])
            diag_tab[fac] = v
            print(f"    {fac:<14}" + "".join(f"{x:9.3f}" for x in v)
                  + f"{v.mean():10.3f}{v.std(ddof=1):8.3f}{int((v>0).sum()):>4}/{len(v)}")

        print("\n  vertex specialisation G, per seed  (own vertex minus mean of the other two)")
        print(f"    {'factor':<14}" + "".join(f"{'s'+str(s):>9}" for s in seeds)
              + f"{'mean':>10}{'sd':>8}{'>0':>6}")
        gap_tab = {}
        for i, (t, fac, c) in enumerate(FACTORS):
            v = np.array([R[s][2][i] for s in seeds])
            gap_tab[fac] = v
            print(f"    {fac:<14}" + "".join(f"{x:+9.4f}" for x in v)
                  + f"{v.mean():+10.4f}{v.std(ddof=1):8.4f}{int((v>0).sum()):>4}/{len(v)}")

        M = np.stack([R[s][0] for s in seeds])
        print("\n  3x3 Spearman matrix, mean +- sd over seeds   (rows = accuracy, cols = lambda)")
        print(f"    {'':<14}{'lambda_R':>16}{'lambda_U1':>16}{'lambda_U2':>16}")
        for i, (t, fac, c) in enumerate(FACTORS):
            cells = []
            for j in range(3):
                cell = fmt(M[:, i, j].mean(), M[:, i, j].std(ddof=1))
                cells.append(("*" + cell.strip()).rjust(16) if j == c else cell)
            print(f"    {fac:<14}" + "".join(cells))
        print("    * = intended diagonal. Off-diagonals are pushed negative by the")
        print("      simplex constraint (the coordinates sum to 1) and are not")
        print("      evidence of suppression.")

        summary["arms"][arm] = {
            "blind": False, "seeds": seeds,
            "diag_rho": {k: v.tolist() for k, v in diag_tab.items()},
            "vertex_gap": {k: v.tolist() for k, v in gap_tab.items()},
            "rho_matrix_mean": M.mean(0).tolist(),
            "rho_matrix_sd": M.std(0, ddof=1).tolist(),
        }

    if "full" in summary["arms"] and "lora_only" in summary["arms"]:
        a, b = summary["arms"]["full"], summary["arms"]["lora_only"]
        print(f"\n{'='*78}\nPRIMARY COMPARISON  Full STEER - LoRA-only, paired by seed\n{'='*78}")
        paired = {}
        for name, key in (("diagonal rho", "diag_rho"), ("vertex gap G", "vertex_gap")):
            print(f"\n  {name}")
            print(f"    {'factor':<14}{'mean diff':>12}{'sd':>9}{'seeds >0':>10}"
                  f"{'t':>8}{'p (two-sided)':>15}")
            for _, fac, _ in FACTORS:
                d = np.array(a[key][fac]) - np.array(b[key][fac])
                t, p = stats.ttest_rel(a[key][fac], b[key][fac])
                print(f"    {fac:<14}{d.mean():+12.4f}{d.std(ddof=1):9.4f}"
                      f"{int((d>0).sum()):>7}/{len(d)}{t:8.2f}{p:15.3f}")
                paired.setdefault(key, {})[fac] = {
                    "per_seed": d.tolist(), "mean": float(d.mean()),
                    "sd": float(d.std(ddof=1)), "n_pos": int((d > 0).sum()),
                    "t": float(t), "p": float(p)}
        print("\n  n = 5: the p-values are reported for completeness and should not")
        print("  carry the argument; the per-seed sign counts and raw differences are")
        print("  the informative part.")
        summary["full_minus_lora_only"] = paired

    dst = os.path.join(args.out_dir, f"summary_{args.field}.json")
    json.dump(summary, open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
