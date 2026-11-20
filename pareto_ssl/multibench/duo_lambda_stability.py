#!/usr/bin/env python
"""
duo_txt lambda* stability — PRE-REGISTERED test.
================================================

Registered 2026-08-21, BEFORE seeds 47-53 were run. At n=5 the observed pattern
(4 of 5 seeds near pure text-uniqueness, 1 at pure redundancy) scored p = 0.197
against a uniform null -- suggestive, not significant, and only 49% powered.

  H0         lambda* is uniform over the 15 grid points of duo_grid(5)
  statistic  max number of seeds whose lambda_R lies within TOL grid steps of
             any observed lambda_R  (i.e. the largest tight cluster)
  TOL        2 grid steps (1 step = 1/14 of the R<->U_text axis)
  test       one-sided, alpha = 0.05, critical value from a 200k-draw uniform null
  target n   12 seeds (42-53) -> 94% power if 80% of seeds truly cluster

FIXED IN ADVANCE so the analysis cannot drift to fit the data:
  * TOL stays 2. Do not widen it after seeing the values.
  * the statistic stays "largest tight cluster". Do not switch to sd, or to
    "fraction below 0.5", or to anything else chosen once the numbers are in.
  * seeds are 42-53, all of them, including any that look like outliers.

Usage:
    python -m pareto_ssl.multibench.duo_lambda_stability \\
        --probe_root $SCRATCH/Output/probe/multibench/mosei/approach4
"""
import argparse
import glob
import json
import os

import numpy as np

TOL_STEPS = 2
N_GRID = 15
ALPHA = 0.05
N_NULL = 200_000


def largest_cluster(steps, tol=TOL_STEPS):
    """Max number of points within `tol` steps of any observed point."""
    steps = np.asarray(steps)
    return int(max(np.sum(np.abs(steps - c) <= tol) for c in steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe_root", required=True,
                    help="directory holding the *filmduo_txt*validation_seed* probe dirs")
    ap.add_argument("--pattern", default="*filmduo_txt*validation_seed*")
    ap.add_argument("--save_json", default=None)
    args = ap.parse_args()

    rows = []
    for d in sorted(glob.glob(os.path.join(args.probe_root, args.pattern))):
        f = os.path.join(d, "probe_validation.json")
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        bl = j.get("best_lambda")
        if bl is None:
            continue
        lam_r = bl[0] if isinstance(bl, list) else bl
        a = j.get("acc2") or {}
        rows.append({"seed": d.split("seed")[-1], "lam_R": float(lam_r),
                     "step": int(round(float(lam_r) * (N_GRID - 1))),
                     "acc2": a.get("zero_included")})

    if len(rows) < 2:
        print(f"  only {len(rows)} runs found under {args.probe_root} — nothing to test")
        return

    steps = [r["step"] for r in rows]
    n = len(steps)
    obs = largest_cluster(steps)

    rng = np.random.default_rng(0)
    null = np.array([largest_cluster(rng.integers(0, N_GRID, n)) for _ in range(N_NULL)])
    p = float((np.sum(null >= obs) + 1) / (N_NULL + 1))
    crit = float(np.quantile(null, 1 - ALPHA))

    print(f"  {'seed':>6s}{'lam_R':>9s}{'step':>6s}{'%redundancy':>13s}"
          f"{'%text-unique':>14s}{'Acc2':>8s}")
    for r in sorted(rows, key=lambda x: x["seed"]):
        acc = f'{r["acc2"]:.2f}' if r["acc2"] is not None else "  -  "
        print(f'  {r["seed"]:>6s}{r["lam_R"]:9.3f}{r["step"]:6d}'
              f'{r["lam_R"]*100:12.0f}%{(1-r["lam_R"])*100:13.0f}%{acc:>8s}')

    print(f"\n  n seeds                       : {n}")
    print(f"  largest cluster (<= {TOL_STEPS} steps)  : {obs} of {n}")
    print(f"  expected under uniform null   : {null.mean():.2f}")
    print(f"  critical value (alpha={ALPHA})     : {crit:.1f}")
    print(f"  p                             : {p:.4f}")
    verdict = ("STABLE — lambda* clusters more than chance"
               if p < ALPHA else
               "NOT ESTABLISHED — indistinguishable from a uniform lambda*")
    print(f"  VERDICT                       : {verdict}")
    if n < 12:
        print(f"  NOTE: pre-registered target is n=12 (94% power). At n={n} a null "
              f"result is inconclusive, not negative.")

    if args.save_json:
        json.dump({"rows": rows, "n": n, "observed": obs, "expected": float(null.mean()),
                   "critical": crit, "p": p, "tol_steps": TOL_STEPS,
                   "alpha": ALPHA, "verdict": verdict},
                  open(args.save_json, "w"), indent=2)
        print(f"  wrote {args.save_json}")


if __name__ == "__main__":
    main()
