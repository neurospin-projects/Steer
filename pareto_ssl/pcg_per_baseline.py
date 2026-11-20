#!/usr/bin/env python
"""Per-baseline PCG on trifeature: how much does a lambda-curve add beyond EACH
fixed baseline, one at a time?

The PCG reported in the paper draft is measured against the union of the fixed
baselines, so it answers "does the curve extend the whole baseline front". It
cannot say which individual baseline the curve dominates and by how much -- a
method could show a large PCG purely by beating the weakest reference.

  PCG(curve | X) = HV(curve u {X}) - HV({X})

is that per-baseline quantity: the hypervolume the curve adds on top of baseline X
alone. Reported in 2-D over (share, U_avg) and 3-D over (share, U1, U2), because a
method strong on one unique axis and weak on the other looks much better in 2-D,
where the average hides it.

Usage
  python pareto_ssl/pcg_per_baseline.py results.json
  python pareto_ssl/pcg_per_baseline.py results.json --methods decomp_R_lc025
"""
import argparse
import json
import sys

import numpy as np


def hv2(pts):
    """Exact 2-D hypervolume, ref (0,0), maximisation: staircase over the front."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    p = p[np.lexsort((-p[:, 1], -p[:, 0]))]
    hv, prev_y = 0.0, 0.0
    for x, y in p:
        if y > prev_y:
            hv += x * (y - prev_y)
            prev_y = y
    return float(hv)


def hv3(pts, n_mc=400_000, seed=0):
    """Monte-Carlo 3-D hypervolume, ref (0,0,0): fraction of the unit cube dominated."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    rng = np.random.default_rng(seed)
    hi = p.max(0)
    if (hi <= 0).any():
        return 0.0
    s = rng.random((n_mc, 3)) * hi
    dom = (s[:, None, :] <= p[None, :, :]).all(-1).any(1)
    return float(dom.mean() * np.prod(hi))


def load(path):
    d = json.load(open(path))
    fixed, curves = {}, {}
    for m, data in d.items():
        if not isinstance(data, dict):
            continue
        if "probes" in data:
            p = data["probes"]
            fixed[m] = np.array([[p.get("share", 0.0),
                                  p.get("unique1", 0.0), p.get("unique2", 0.0)]])
        elif "curve" in data:
            c = data["curve"]
            n = len(c["lambdas"])
            curves[m] = np.array([[c["share"][i], c["unique1"][i], c["unique2"][i]]
                                  for i in range(n)])
    return fixed, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="restrict to these lambda-methods (default: all curves)")
    ap.add_argument("--n_mc", type=int, default=400_000)
    a = ap.parse_args()

    fixed, curves = load(a.results)
    if not curves:
        sys.exit("no lambda-curves in that file (need a 'curve' entry per method)")
    if a.methods:
        curves = {k: v for k, v in curves.items() if k in a.methods}
    to2 = lambda P: np.stack([P[:, 0], (P[:, 1] + P[:, 2]) / 2], 1)

    print(f"\nbaselines: {', '.join(sorted(fixed))}")
    print(f"curves   : {', '.join(sorted(curves))}\n")
    print("Fixed baselines, standalone hypervolume")
    print(f"  {'baseline':22s} {'share':>7s} {'U1':>7s} {'U2':>7s} {'HV 2-D':>9s} {'HV 3-D':>9s}")
    for b, P in sorted(fixed.items(), key=lambda kv: -hv2(to2(kv[1]))):
        print(f"  {b:22s} {P[0,0]:7.4f} {P[0,1]:7.4f} {P[0,2]:7.4f} "
              f"{hv2(to2(P)):9.4f} {hv3(P, a.n_mc):9.4f}")

    for m, C in sorted(curves.items()):
        print(f"\nPCG of {m} against each baseline alone")
        print(f"  {'baseline':22s} {'2-D PCG':>9s} {'as % of base':>13s} "
              f"{'3-D PCG':>9s} {'as % of base':>13s} {'dominated?':>11s}")
        for b, P in sorted(fixed.items()):
            b2, c2 = to2(P), to2(C)
            g2 = hv2(np.vstack([c2, b2])) - hv2(b2)
            g3 = hv3(np.vstack([C, P]), a.n_mc) - hv3(P, a.n_mc)
            base2, base3 = hv2(b2), hv3(P, a.n_mc)
            # a baseline is dominated if some curve point is >= it on all three axes
            dom = bool((C >= P[0] - 1e-12).all(1).any())
            print(f"  {b:22s} {g2:9.4f} {100*g2/max(base2,1e-9):12.1f}% "
                  f"{g3:9.4f} {100*g3/max(base3,1e-9):12.1f}% {str(dom):>11s}")
        allb = np.vstack(list(fixed.values()))
        u2 = hv2(np.vstack([to2(C), to2(allb)])) - hv2(to2(allb))
        u3 = hv3(np.vstack([C, allb]), a.n_mc) - hv3(allb, a.n_mc)
        print(f"  {'— vs the UNION —':22s} {u2:9.4f} {'':13s} {u3:9.4f}")


if __name__ == "__main__":
    main()
