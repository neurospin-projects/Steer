#!/usr/bin/env python3
"""Analysis for pid_encoder_vs_readout.py: 3x3 PID correlation matrices, in bits.

The claim under test, stated as a correlation: preference coordinate c should
raise the PID component that c is supposed to control.

    lambda_R   ->  R  component of  PID(X1, X2 ; yhat)  with Y = shape
    lambda_U1  ->  U1 component                          with Y = deformation
    lambda_U2  ->  U2 component                          with Y = texture

Those three pairings are the DIAGONAL of each 3x3 matrix; the off-diagonal cells
are the cross-talk. Spearman is taken across the 15 preferences WITHIN a seed and
then summarised over seeds as mean +- sd, with the count of seeds whose rho has
the predicted sign and the count that clear |rho| >= 0.521 (p < 0.05, n = 15).

UNDEFINED CORRELATIONS ARE NOT ZERO. Spearman is undefined when either vector is
constant, which happens by construction in two places:

  * a preference-independent (blind) encoder under `enc_swept` -- the encoder
    output does not move, so every PID component is constant;
  * a PID component that is pinned at the floor (e.g. U2 under Y = deformation).

Those cells print `undef` with the number of seeds affected, and they are excluded
from the mean rather than counted as 0.000.
"""
import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

# the component each target contributes to the diagonal
DIAG = [("share", "R"), ("unique1", "U1"), ("unique2", "U2")]
COORD = ["enc_R", "enc_U1", "enc_U2"]
CLABEL = [r"lam_R", r"lam_U1", r"lam_U2"]
MLABEL = ["R @ Y=shape", "U1 @ Y=deform", "U2 @ Y=texture"]
SIG = 0.521                      # |rho| for p<0.05 two-sided at n=15
# Appendix D, table 4 (coupled preference, seed 42, scale 1.0)
APPENDIX_D = {"share": 0.968, "unique1": 0.968, "unique2": 0.952}


def spearman(x, y):
    """Spearman rho, or NaN when either vector is constant (UNDEFINED, not 0)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")

    def rk(v):
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[o] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            m = v == u
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    a, b = rk(x), rk(y)
    a -= a.mean(); b -= b.mean()
    d = math.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def load(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "pid_cells_*.csv"))):
        for r in csv.DictReader(open(p)):
            for k in ("enc_R", "enc_U1", "enc_U2", "ro_R", "ro_U1", "ro_U2",
                      "probe_acc", "R", "U1", "U2", "S", "enc_scale",
                      "floor_R", "floor_U1", "floor_U2"):
                r[k] = float(r[k])
            r["seed"] = int(r["seed"])
            r["enc"] = tuple(round(r[k], 4) for k in COORD)
            r["ro"] = tuple(round(r[k], 4) for k in ("ro_R", "ro_U1", "ro_U2"))
            rows.append(r)
    return rows


def fmt(v, sd=None, n=None, nsig=None):
    if isinstance(v, float) and math.isnan(v):
        return "     undef     "
    s = f"{v:+.3f}"
    if sd is not None and not math.isnan(sd):
        s += f"+-{sd:.3f}"
    if n is not None:
        s += f"[{n}/{nsig}]"
    return f"{s:>16}"


def matrix(rows, axis, keyfilter):
    """3x3 Spearman per seed: rows = coordinate of `axis`, cols = diagonal component.

    `axis` is "enc" when the encoder preference is the swept variable and "ro" when
    the read-out preference is. Returns {seed: 3x3 array} plus the per-cell ranges.
    """
    sel = [r for r in rows if keyfilter(r)]
    per_seed, ranges = {}, defaultdict(list)
    for s in sorted({r["seed"] for r in sel}):
        M = np.full((3, 3), np.nan)
        for mi, (tgt, comp) in enumerate(DIAG):
            pts = {}
            for r in sel:
                if r["seed"] == s and r["target"] == tgt:
                    pts[r[axis]] = r[comp]
            if len(pts) < 3:
                continue
            lams = sorted(pts)
            vals = [pts[l] for l in lams]
            ranges[mi].append(max(vals) - min(vals))
            for ci in range(3):
                M[ci, mi] = spearman([l[ci] for l in lams], vals)
        per_seed[s] = M
    return per_seed, {mi: (float(np.mean(v)), float(np.std(v))) for mi, v in ranges.items()}


def summarise(per_seed):
    A = np.stack([per_seed[s] for s in sorted(per_seed)]) if per_seed else np.empty((0, 3, 3))
    out = np.full((3, 3), np.nan), np.full((3, 3), np.nan), \
        np.zeros((3, 3), int), np.zeros((3, 3), int), np.zeros((3, 3), int)
    mean, sd, npos, nsig, nundef = out
    for i in range(3):
        for j in range(3):
            v = A[:, i, j] if len(A) else np.array([])
            ok = v[~np.isnan(v)]
            nundef[i, j] = int(np.isnan(v).sum())
            if len(ok):
                mean[i, j] = ok.mean(); sd[i, j] = ok.std()
                npos[i, j] = int((ok > 0).sum())
                nsig[i, j] = int((ok > SIG).sum())
    return mean, sd, npos, nsig, nundef, len(A)


def print_matrix(title, per_seed, ranges, note=""):
    mean, sd, npos, nsig, nundef, n = summarise(per_seed)
    print(f"\n  {title}   (n={n} seeds) {note}")
    print("    " + " " * 10 + "".join(f"{m:>18}" for m in MLABEL))
    for i in range(3):
        cells = []
        for j in range(3):
            c = fmt(mean[i, j], sd[i, j], npos[i, j], nsig[i, j])
            if nundef[i, j]:
                c = f"{'undef x' + str(nundef[i,j]):>16}" if math.isnan(mean[i, j]) \
                    else c + f"(u{nundef[i,j]})"
            cells.append(f"{c:>18}")
        star = "  <- diagonal" if i == 0 else ""
        print(f"    {CLABEL[i]:<10}" + "".join(cells))
    print("    range (bits), mean+-sd over seeds: " + "   ".join(
        f"{MLABEL[mi]} {ranges.get(mi, (float('nan'),0))[0]:.3f}"
        f"+-{ranges.get(mi, (float('nan'),0))[1]:.3f}" for mi in range(3)))
    return mean, ranges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261119_pid_encvsro")
    a = ap.parse_args()
    rows = load(a.dir)
    if not rows:
        raise SystemExit(f"no pid_cells_*.csv under {a.dir}")
    arms = sorted({r["arm"] for r in rows})
    scales = sorted({r["enc_alpha_setting"] for r in rows})
    print(f"loaded {len(rows)} PID cells; arms={arms}; scales={scales}; "
          f"seeds={sorted({r['seed'] for r in rows})}; "
          f"configs={sorted({r['config'] for r in rows})}")

    for f in sorted(glob.glob(os.path.join(a.dir, "pid_meta_*.json"))):
        m = json.load(open(f))
        sens = m.get("encoder_sensitivity") or {}
        mx = max((v["max_abs_dev"] for v in sens.values()), default=float("nan"))
        print(f"   {m['arm']:<10} s{m['seed']} scale={m['enc_scale']:.3f} "
              f"({m['enc_alpha_setting']})  enc_cond={m['enc_cond']}  "
              f"encoder sensitivity max|dblock| = {mx:.3e}"
              + ("  <- EXACT invariant control" if mx == 0.0 else ""))

    out = {}
    for arm in arms:
        for sc in scales:
            base = [r for r in rows if r["arm"] == arm and r["enc_alpha_setting"] == sc]
            if not base:
                continue
            print(f"\n{'='*118}\nARM = {arm}   adapter scale = {sc}"
                  f"   ({'TRAINED' if sc == 'meta' else 'as Appendix D'})\n{'='*118}")

            # (1) coupled: Appendix D's own configuration
            ps, rg = matrix(base, "enc", lambda r: r["config"] == "coupled")
            if ps:
                m, _ = print_matrix("CONFIG 1 -- COUPLED encoder+read-out (= Appendix D)",
                                    ps, rg)
                print("    Appendix D reported diagonal (seed 42, scale 1.0): "
                      + ", ".join(f"{MLABEL[i]} +{APPENDIX_D[DIAG[i][0]]:.3f}"
                                  for i in range(3)))
                out[f"{arm}|{sc}|coupled"] = {"mean": m.tolist(), "range": rg}

            # (2) encoder swept, read-out held fixed -- one matrix per fixed read-out
            ros = sorted({r["ro"] for r in base if r["config"] == "enc_swept"})
            for ro in ros:
                ps, rg = matrix(base, "enc",
                                lambda r, ro=ro: (r["config"] == "enc_swept"
                                                  and r["ro"] == ro))
                if ps:
                    m, _ = print_matrix(
                        f"CONFIG 2 -- ENCODER swept, READ-OUT FIXED at "
                        f"({ro[0]:.2f},{ro[1]:.2f},{ro[2]:.2f})", ps, rg)
                    out[f"{arm}|{sc}|enc_swept|{ro}"] = {"mean": m.tolist(), "range": rg}

            # (3) encoder pinned at the centroid, read-out swept
            ps, rg = matrix(base, "ro", lambda r: r["config"] == "enc_centroid")
            if ps:
                m, _ = print_matrix("CONFIG 3 -- ENCODER PINNED at the centroid, "
                                    "READ-OUT swept", ps, rg,
                                    note="(rows are the READ-OUT coordinate)")
                out[f"{arm}|{sc}|enc_centroid"] = {"mean": m.tolist(), "range": rg}

    # ---- the headline contrast, diagonal only --------------------------------
    print(f"\n{'='*118}\nDIAGONAL SUMMARY -- the claim, one row per configuration"
          f"\n{'='*118}")
    print(f"  {'arm':<10} {'scale':<6} {'configuration':<44} "
          + "".join(f"{m:>18}" for m in MLABEL))
    for k, v in out.items():
        arm, sc, cfg = k.split("|")[0], k.split("|")[1], "|".join(k.split("|")[2:])
        d = [v["mean"][i][i] for i in range(3)]
        print(f"  {arm:<10} {sc:<6} {cfg:<44} "
              + "".join(f"{fmt(x):>18}" for x in d))
    json.dump(out, open(os.path.join(a.dir, "pid_correlations.json"), "w"), indent=1)
    print(f"\nwrote {a.dir}/pid_correlations.json")


if __name__ == "__main__":
    main()
