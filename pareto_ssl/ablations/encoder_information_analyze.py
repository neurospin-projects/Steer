#!/usr/bin/env python3
"""Analysis + figures for encoder_information_probe.py.

Reads per_lambda_measures.csv and answers the reviewer's question in the form
they posed it: does lambda_c move the information content of the frozen encoder
representation that lambda_c is supposed to control?

Three TARGETED measures, one per preference coordinate (spec section 4):

    lam_R   -> shared(R)  = min( I_LB(h1;R), I_LB(h2;R) )
               an operational proxy for information about the shared factor that
               is reachable from BOTH modalities. It is not redundancy and not a
               PID term: min of two lower bounds is itself only a heuristic.
    lam_U1  -> I_LB(h1; U1 | R)
    lam_U2  -> I_LB(h2; U2 | R)

All bounds are H(Y) - CE_test of a linear softmax decoder, in bits. A bound can
only understate the information, so a FLAT curve is weaker evidence of absence
than a RISING curve is of presence -- stated here because the expected result is
the rising one and the honest failure mode is the flat one.

Spearman rho is computed across the 15 preferences WITHIN a seed, then
summarised over seeds as mean +/- sd with the count of seeds whose rho has the
predicted sign. With 15 points, |rho| >= 0.521 is p < 0.05 two-sided.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

ARMS = ["neither", "loss_only", "lora_only", "full"]
NICE = {"neither": "Neither (blind enc, uniform loss)",
        "loss_only": "Loss-only (blind enc, weighted loss)",
        "lora_only": "LoRA-only (cond enc, uniform loss)",
        "full": "Full STEER (cond enc, weighted loss)"}
COORD = {"share": "lam_R", "unique1": "lam_U1", "unique2": "lam_U2"}
VERTEX = {"share": (1.0, 0.0, 0.0), "unique1": (0.0, 1.0, 0.0),
          "unique2": (0.0, 0.0, 1.0)}


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")

    def rank(v):
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[o] = np.arange(len(v), dtype=float)
        # average ties
        s = np.sort(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            if j > i:
                r[np.isin(v, s[i])] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    rx -= rx.mean(); ry -= ry.mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("lam_R", "lam_U1", "lam_U2", "test_acc", "test_ce_bits",
                  "H_bits", "mi_lb_bits", "best_C"):
            r[k] = float(r[k])
        r["seed"] = int(r["seed"])
    return rows


def build(rows, field="mi_lb_bits"):
    """(arm, seed) -> {measure -> {lam -> value}} plus the ordered lam list."""
    out = defaultdict(lambda: defaultdict(dict))
    lams = []
    for r in rows:
        lam = (round(r["lam_R"], 6), round(r["lam_U1"], 6), round(r["lam_U2"], 6))
        if lam not in lams:
            lams.append(lam)
        out[(r["arm"], r["seed"])][r["measure"]][lam] = r[field]
    lams.sort(key=lambda p: (-p[0], -p[1]))
    return out, lams


def targeted(tbl, lams):
    """The three targeted measures as vectors over `lams`."""
    sh = [min(tbl["h1__share"][l], tbl["h2__share"][l]) for l in lams]
    u1 = [tbl["h1_R__unique1"][l] for l in lams]
    u2 = [tbl["h2_R__unique2"][l] for l in lams]
    return {"shared": sh, "deform_h1": u1, "texture_h2": u2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_encoder_info")
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "per_lambda_measures.csv"))
    out = {}

    for field, tag in (("mi_lb_bits", "mi"), ("test_acc", "acc")):
        tbls, lams = build(rows, field)
        seeds = sorted({s for (_, s) in tbls})
        arms = [x for x in ARMS if any(k[0] == x for k in tbls)]

        # ---- 3x3 Spearman: preference coordinate vs targeted measure ----------
        corr = {}
        for arm in arms:
            per_seed = []
            for s in seeds:
                if (arm, s) not in tbls:
                    continue
                t = targeted(tbls[(arm, s)], lams)
                M = np.zeros((3, 3))
                for ci, c in enumerate((0, 1, 2)):
                    coord = [l[c] for l in lams]
                    for mi, m in enumerate(("shared", "deform_h1", "texture_h2")):
                        M[ci, mi] = spearman(coord, t[m])
                per_seed.append(M)
            A = np.stack(per_seed)
            corr[arm] = {
                "per_seed": A.tolist(),
                "mean": np.nanmean(A, 0).tolist(),
                "sd": np.nanstd(A, 0, ddof=0).tolist(),
                # diagonal = the claim: coordinate c steers measure c
                "diag_mean": [float(np.nanmean(A[:, i, i])) for i in range(3)],
                "diag_sd": [float(np.nanstd(A[:, i, i], ddof=0)) for i in range(3)],
                "diag_n_positive": [int(np.nansum(A[:, i, i] > 0)) for i in range(3)],
                "diag_n_sig_positive": [int(np.nansum(A[:, i, i] > 0.521))
                                        for i in range(3)],
                "n_seeds": int(A.shape[0]),
            }

        # ---- vertex table -----------------------------------------------------
        verts = {}
        for arm in arms:
            v = {}
            for name, lam in VERTEX.items():
                col = {}
                for m in ("shared", "deform_h1", "texture_h2"):
                    vals = [targeted(tbls[(arm, s)], lams)[m][lams.index(lam)]
                            for s in seeds if (arm, s) in tbls]
                    col[m] = [float(np.mean(vals)), float(np.std(vals, ddof=0))]
                v[name] = col
            verts[arm] = v

        # ---- range across the simplex (is there ANY movement at all?) ---------
        spread = {}
        for arm in arms:
            d = {}
            for m in ("shared", "deform_h1", "texture_h2"):
                rr = []
                for s in seeds:
                    if (arm, s) not in tbls:
                        continue
                    y = targeted(tbls[(arm, s)], lams)[m]
                    rr.append(max(y) - min(y))
                d[m] = [float(np.mean(rr)), float(np.std(rr, ddof=0))]
            spread[arm] = d

        # ---- adapter mass, not semantics --------------------------------------
        # LoRADualLayer.forward_mix applies UNNORMALISED coefficients:
        #     theta(w) = W + (alpha/r) [ w_R dW_R + w_U dW_U ]
        # and modality m is handed (lam_R, lam_U{m}), so the total amount of
        # adapter applied to it is lam_R + lam_U{m} = 1 - lam_U{other}, not 1.
        # lambda therefore moves TWO things at once: which branch dominates, and
        # how far the weights leave W. This correlates each modality's unique
        # information against that total mass, which is the confound.
        mass = {"deform_h1": [l[0] + l[1] for l in lams],
                "texture_h2": [l[0] + l[2] for l in lams]}
        amass = {}
        for arm in arms:
            d = {}
            for m, mv in mass.items():
                rr = [spearman(mv, targeted(tbls[(arm, s)], lams)[m])
                      for s in seeds if (arm, s) in tbls]
                rr = [r for r in rr if not math.isnan(r)]
                d[m] = {"mean": float(np.mean(rr)) if rr else float("nan"),
                        "sd": float(np.std(rr, ddof=0)) if rr else float("nan"),
                        "n_negative": int(sum(1 for r in rr if r < 0)),
                        "n_seeds": len(rr)}
            amass[arm] = d

        out[tag] = {"corr": corr, "vertices": verts, "simplex_range": spread,
                    "adapter_mass_corr": amass,
                    "lambdas": [list(l) for l in lams], "seeds": seeds}

    # ---- measured lambda-invariance of h (the section-5 control) -------------
    inv = {}
    for arm in ARMS:
        devs = []
        for s in (42, 43, 44, 45, 46):
            p = os.path.join(a.dir, f"{arm}_s{s}.json")
            if os.path.exists(p):
                j = json.load(open(p))
                devs.append(j["lambda_invariance"]["h1_max_abs_dev"])
        if devs:
            inv[arm] = {"h1_max_abs_dev_mean": float(np.mean(devs)),
                        "per_seed": devs}
    out["lambda_invariance"] = inv

    with open(os.path.join(a.dir, "stats.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---- console report -------------------------------------------------------
    for tag, title in (("mi", "MI LOWER BOUND (bits)"), ("acc", "TEST TOP-1")):
        o = out[tag]
        print(f"\n===== {title} =====")
        print("\nDiagonal Spearman rho (coordinate c vs measure c), mean+-sd over seeds"
              "  [n>0 / n>0.521]")
        print(f"{'arm':<12} {'lam_R->shared':>22} {'lam_U1->deform(h1)':>24} "
              f"{'lam_U2->texture(h2)':>24}")
        for arm in [x for x in ARMS if x in o["corr"]]:
            c = o["corr"][arm]
            cells = []
            for i in range(3):
                cells.append(f"{c['diag_mean'][i]:+.3f}+-{c['diag_sd'][i]:.3f} "
                             f"[{c['diag_n_positive'][i]}/{c['diag_n_sig_positive'][i]}]")
            print(f"{arm:<12} {cells[0]:>22} {cells[1]:>24} {cells[2]:>24}")

        print("\nRange across the 15 preferences (max-min), mean+-sd over seeds")
        print(f"{'arm':<12} {'shared':>16} {'deform(h1)':>16} {'texture(h2)':>16}")
        for arm in [x for x in ARMS if x in o["simplex_range"]]:
            r = o["simplex_range"][arm]
            print(f"{arm:<12} "
                  f"{r['shared'][0]:>9.4f}+-{r['shared'][1]:.4f} "
                  f"{r['deform_h1'][0]:>9.4f}+-{r['deform_h1'][1]:.4f} "
                  f"{r['texture_h2'][0]:>9.4f}+-{r['texture_h2'][1]:.4f}")

        print("\nSpearman rho( total adapter mass applied to modality m , that "
              "modality's unique information )")
        print(f"{'arm':<12} {'mass(h1) vs deform(h1)':>26} {'mass(h2) vs texture(h2)':>27}")
        for arm in [x for x in ARMS if x in o["adapter_mass_corr"]]:
            d = o["adapter_mass_corr"][arm]
            cells = [f"{d[m]['mean']:+.3f}+-{d[m]['sd']:.3f} "
                     f"[{d[m]['n_negative']}/{d[m]['n_seeds']} neg]"
                     for m in ("deform_h1", "texture_h2")]
            print(f"{arm:<12} {cells[0]:>26} {cells[1]:>27}")

        print("\nVertex comparison (value of each measure AT each vertex)")
        for arm in [x for x in ARMS if x in o["vertices"]]:
            print(f"  {NICE[arm]}")
            for vn in ("share", "unique1", "unique2"):
                c = o["vertices"][arm][vn]
                print(f"    @{vn:<8} shared {c['shared'][0]:.4f}+-{c['shared'][1]:.4f}"
                      f"   deform(h1) {c['deform_h1'][0]:.4f}+-{c['deform_h1'][1]:.4f}"
                      f"   texture(h2) {c['texture_h2'][0]:.4f}+-{c['texture_h2'][1]:.4f}")

    print("\n===== lambda-invariance of h (max |h(lam_i) - h(lam_0)| on test) =====")
    for arm, d in inv.items():
        print(f"  {arm:<12} {d['h1_max_abs_dev_mean']:.3e}")
    print(f"\nwrote {a.dir}/stats.json")


if __name__ == "__main__":
    main()
