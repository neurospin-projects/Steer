#!/usr/bin/env python3
"""Analysis for encoder_capacity_probe.py.

Three questions, kept apart because the spec asks for them to be kept apart:

  PRESERVATION  is the factor still in h at all?            -> full-width value
  ORGANISATION  does lambda decide WHICH directions hold it? -> does the
                preference correlation appear once D is cut, with a basis that
                cannot depend on lambda?
  ACCESSIBILITY how cheap is it to read out?                 -> the value at each D

Plus the adaptation-magnitude confound, separated into its two parts:
  coefficient mass   lam_R + lam_U{m}, what forward_mix multiplies the adapters by
  actual weight change  ||dW(lam)||_F, which also depends on each branch's own
                     norm and on the angle between them.
At CONSTANT coefficient mass the preferences still differ in shared-unique
ratio, hence in ||dW||_F, so that contrast tests which of the two the
representation actually responds to.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoder_information_analyze import ARMS, NICE, spearman   # noqa: E402

DIMS = (4, 8, 16, 32, 64, 128, 256, 512)
# targeted measure -> (how it is built, which preference coordinate should drive it)
TARGETS = ("shared", "deform_h1", "texture_h2")
COORD_OF = {"shared": 0, "deform_h1": 1, "texture_h2": 2}


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("lam_R", "lam_U1", "lam_U2", "coef_mass", "test_acc",
                  "test_ce_bits", "H_bits", "mi_lb_bits", "best_C"):
            r[k] = float(r[k])
        r["seed"] = int(r["seed"]); r["D"] = int(r["D"])
    return rows


def index(rows, field):
    """(arm, seed, D, basis) -> {measure -> {lam -> value}}, plus ordered lams."""
    out = defaultdict(lambda: defaultdict(dict))
    lams = []
    for r in rows:
        lam = (round(r["lam_R"], 6), round(r["lam_U1"], 6), round(r["lam_U2"], 6))
        if lam not in lams:
            lams.append(lam)
        out[(r["arm"], r["seed"], r["D"], r["basis"])][r["measure"]][lam] = r[field]
    lams.sort(key=lambda p: (-p[0], -p[1]))
    return out, lams


def targeted(tbl, lams):
    return {"shared": [min(tbl["h1__share"][l], tbl["h2__share"][l]) for l in lams],
            "deform_h1": [tbl["h1_R__unique1"][l] for l in lams],
            "texture_h2": [tbl["h2_R__unique2"][l] for l in lams]}


def within_mass_rho(x, y, mass, min_n=3):
    """Spearman of y vs x computed WITHIN each constant-mass group, then pooled.

    Holding the coefficient mass fixed removes the forward_mix confound; what is
    left inside a group is purely the shared-unique ratio. Groups are averaged
    weighted by size, which is a rank analogue of a partial correlation.
    """
    g = defaultdict(list)
    for xi, yi, mi in zip(x, y, mass):
        g[round(mi, 6)].append((xi, yi))
    num = den = 0.0
    for _, pts in g.items():
        if len(pts) < min_n:
            continue
        r = spearman([p[0] for p in pts], [p[1] for p in pts])
        if not math.isnan(r):
            num += r * len(pts); den += len(pts)
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_capacity")
    ap.add_argument("--field", default="mi_lb_bits", choices=("mi_lb_bits", "test_acc"))
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "capacity_measures.csv"))
    tbls, lams = index(rows, a.field)
    seeds = sorted({k[1] for k in tbls})
    arms = [x for x in ARMS if any(k[0] == x for k in tbls)]
    unit = "bits" if a.field == "mi_lb_bits" else "top-1"
    out = {"field": a.field, "dims": list(DIMS), "seeds": seeds}

    # ---------------------------------------------------------------- accessibility
    print(f"\n===== ACCESSIBILITY: {unit}, mean over the 15 preferences and 5 seeds =====")
    acc = {}
    for basis in ("pca", "rand"):
        print(f"\n  basis = {basis}")
        print(f"    {'arm':<11}" + "".join(f"{d:>9}" for d in DIMS))
        for tgt in TARGETS:
            print(f"    -- {tgt}")
            for arm in arms:
                vals = []
                for D in DIMS:
                    v = [np.mean(targeted(tbls[(arm, s, D, basis)], lams)[tgt])
                         for s in seeds if (arm, s, D, basis) in tbls]
                    vals.append(float(np.mean(v)) if v else float("nan"))
                acc[(basis, tgt, arm)] = vals
                print(f"    {arm:<11}" + "".join(f"{v:>9.3f}" for v in vals))
    out["accessibility"] = {f"{b}|{t}|{a_}": v for (b, t, a_), v in acc.items()}

    # ------------------------------------------------------------------ organisation
    print(f"\n===== ORGANISATION: diagonal Spearman rho(coordinate, its own measure) "
          f"at each D =====")
    print("   (|rho| >= 0.521 is p<0.05 at n=15; [n seeds in the predicted direction])")
    org = {}
    for basis in ("pca", "rand"):
        for arm in arms:
            print(f"\n  {basis:<5} {NICE[arm]}")
            print(f"    {'D':>5}  " + "".join(f"{t:>26}" for t in TARGETS))
            for D in DIMS:
                cells, store = [], {}
                for tgt in TARGETS:
                    rr = []
                    for s in seeds:
                        k = (arm, s, D, basis)
                        if k not in tbls:
                            continue
                        T = targeted(tbls[k], lams)
                        rr.append(spearman([l[COORD_OF[tgt]] for l in lams], T[tgt]))
                    rr = [r for r in rr if not math.isnan(r)]
                    if not rr:
                        cells.append(f"{'flat (lambda-blind)':>26}")
                        store[tgt] = None
                        continue
                    m, sd = float(np.mean(rr)), float(np.std(rr))
                    npos = int(sum(1 for r in rr if r > 0))
                    cells.append(f"{m:+.3f}±{sd:.3f} [{npos}/{len(rr)}]".rjust(26))
                    store[tgt] = {"mean": m, "sd": sd, "n_pos": npos, "n": len(rr)}
                org[f"{basis}|{arm}|{D}"] = store
                print(f"    {D:>5}  " + "".join(cells))
    out["organisation"] = org

    # ----------------------------------------------------- adaptation magnitude
    print("\n===== ADAPTATION MAGNITUDE =====")
    norms = {}
    for arm in arms:
        rec = []
        for s in seeds:
            p = os.path.join(a.dir, f"{arm}_s{s}.json")
            if os.path.exists(p):
                j = json.load(open(p))
                if j["lora"]["m1"]:
                    rec.append(j)
        if not rec:
            print(f"  {arm:<11} no adapter (lambda-blind)")
            continue
        for m in ("m1", "m2"):
            r = [j["lora"][m]["dW_R_fro"] / j["lora"][m]["W_fro"] for j in rec]
            u = [j["lora"][m]["dW_U_fro"] / j["lora"][m]["W_fro"] for j in rec]
            c = [j["lora"][m]["cos_R_U"] for j in rec]
            print(f"  {arm:<11} {m}  ||dW_R||/||W|| {np.mean(r):.3f}±{np.std(r):.3f}   "
                  f"||dW_U||/||W|| {np.mean(u):.3f}±{np.std(u):.3f}   "
                  f"cos(dW_R,dW_U) {np.mean(c):+.3f}±{np.std(c):.3f}")
            norms[f"{arm}|{m}"] = {"dW_R_over_W": [float(np.mean(r)), float(np.std(r))],
                                   "dW_U_over_W": [float(np.mean(u)), float(np.std(u))],
                                   "cos": [float(np.mean(c)), float(np.std(c))]}
        # ||dW|| at CONSTANT coefficient mass: pure shared-unique ratio contrast
        j = rec[0]
        print(f"    {arm}: ||dW(lam)||/||W|| for modality 1 at constant coefficient mass")
        by_mass = defaultdict(list)
        for e in j["lora"]["m1"]["per_lambda"]:
            by_mass[round(e["coef_mass"], 3)].append(e)
        for mass in sorted(by_mass, reverse=True):
            es = sorted(by_mass[mass], key=lambda e: e["lam"][0], reverse=True)
            if len(es) < 2:
                continue
            txt = "  ".join(f"R{e['lam'][0]:.2f}/U{e['lam'][1]:.2f}:{e['dW_over_W']:.3f}"
                            for e in es)
            print(f"      mass={mass:.2f}  {txt}")
    out["lora_norms"] = norms

    # does the representation track coefficient mass, or the actual ||dW||?
    print("\n  Spearman WITHIN constant coefficient mass (ratio contrast only), "
          "at D=512 / 64 / 16")
    print(f"    {'arm':<11}{'D':>5}  {'rho(||dW||, deform h1)':>24}"
          f"{'rho(||dW||, texture h2)':>25}")
    wm = {}
    for arm in arms:
        for D in (512, 64, 16):
            cells = []
            for m, tgt in (("m1", "deform_h1"), ("m2", "texture_h2")):
                rr = []
                for s in seeds:
                    k = (arm, s, D, "pca")
                    p = os.path.join(a.dir, f"{arm}_s{s}.json")
                    if k not in tbls or not os.path.exists(p):
                        continue
                    j = json.load(open(p))
                    if not j["lora"][m]:
                        continue
                    nmap = {tuple(round(v, 6) for v in e["lam"]): e["dW_over_W"]
                            for e in j["lora"][m]["per_lambda"]}
                    mmap = {tuple(round(v, 6) for v in e["lam"]): e["coef_mass"]
                            for e in j["lora"][m]["per_lambda"]}
                    T = targeted(tbls[k], lams)[tgt]
                    rr.append(within_mass_rho([nmap[l] for l in lams], T,
                                              [mmap[l] for l in lams]))
                rr = [r for r in rr if not math.isnan(r)]
                cells.append(f"{np.mean(rr):+.3f}±{np.std(rr):.3f} "
                             f"[{int(sum(1 for r in rr if r < 0))}/{len(rr)} neg]".rjust(24)
                             if rr else f"{'n/a':>24}")
            wm[f"{arm}|{D}"] = cells
            print(f"    {arm:<11}{D:>5}  {cells[0]}{cells[1]:>25}")

    # ------------------------------------------------------------------ PCA spectrum
    print("\n===== PCA spectrum: fraction of h's variance in the first D pooled PCs =====")
    print(f"  {'arm':<11}" + "".join(f"{d:>8}" for d in DIMS))
    spec = {}
    for arm in arms:
        vs = []
        for D in DIMS:
            v = [json.load(open(os.path.join(a.dir, f"{arm}_s{s}.json")))
                 ["pca_explained_var_ratio"][str(D)] for s in seeds
                 if os.path.exists(os.path.join(a.dir, f"{arm}_s{s}.json"))]
            vs.append(float(np.mean(v)))
        spec[arm] = vs
        print(f"  {arm:<11}" + "".join(f"{v:>8.4f}" for v in vs))
    out["pca_spectrum"] = spec

    with open(os.path.join(a.dir, f"stats_{a.field}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {a.dir}/stats_{a.field}.json")


if __name__ == "__main__":
    main()
