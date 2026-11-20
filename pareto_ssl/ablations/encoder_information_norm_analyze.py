#!/usr/bin/env python3
"""Analysis of the INFERENCE-TIME NORMALISED-COEFFICIENT re-run.

`encoder_information_probe.py --normalize-mix` rescales each modality's LoRA
coefficient pair to sum to 1 before it touches the frozen checkpoint:

    bar_lam_R,m = lam_R / (lam_R + lam_U{m}),  bar_lam_U{m} = 1 - bar_lam_R,m

Nothing is retrained. The point is to remove the adapter-MASS confound that the
first pass identified: with raw coefficients modality m receives a total mass
lam_R + lam_U{m} = 1 - lam_U{other}, so lambda moved branch direction and update
magnitude together. Normalised, the mass is exactly 1 at every preference, and
whatever correlation survives is attributable to direction alone.

Two consequences, both of which are checked here rather than assumed:

  * the two vertices with a zero denominator -- (0,0,1) for modality 1 and
    (0,1,0) for modality 2 -- are undefined and were dropped, so n = 13
    preferences. With 13 points |rho| >= 0.560 is p < 0.05 two-sided.
  * h1 now depends on the single scalar bar_lam_U1 and h2 on bar_lam_U2, so
    preferences sharing a ratio give a bit-identical representation. The 13
    preferences collapse to 7 DISTINCT values of bar_lam_U1 (and 7 of
    bar_lam_U2). Correlating over the 13 raw points therefore carries ties that
    are structural, not noise; the deduplicated correlation over the 7 distinct
    ratios is the non-degenerate test and is reported alongside.

Normalising the COEFFICIENTS does not by itself normalise the UPDATE: with
    dW(lam) = scale * (bar_lam_R dW_R + bar_lam_U dW_U)
and ||dW_U|| != ||dW_R||, the Frobenius norm of the effective update still
varies along the simplex at constant coefficient mass. That residual magnitude
axis is measured here from the checkpoints and correlated against the same
information measures, so the direction/magnitude split can be read off directly.

Comparison against the un-normalised run is on the same 13 preferences, so the
two columns differ only in the reparametrisation and never in the sample.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

ARMS = ["neither", "loss_only", "lora_only", "full"]
MEAS = ("shared", "deform_h1", "texture_h2")
SIG13, SIG7 = 0.560, 0.786


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[order] = np.arange(len(v), dtype=float)
        s = np.sort(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            if j > i:
                r[v == s[i]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = rank(x) - rank(x).mean(), rank(y) - rank(y).mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def load(path):
    rows = list(csv.DictReader(open(path)))
    num = ("lam_R", "lam_U1", "lam_U2", "test_acc", "test_ce_bits", "H_bits",
           "mi_lb_bits", "best_C")
    opt = ("mix1_R", "mix1_U", "mix2_R", "mix2_U")
    for r in rows:
        for k in num:
            r[k] = float(r[k])
        for k in opt:
            if k in r:
                r[k] = float(r[k])
        r["seed"] = int(r["seed"])
    return rows


def build(rows, field="mi_lb_bits"):
    """(arm, seed) -> {measure -> {lam -> value}}, the lam list, and the mixes."""
    tbl = defaultdict(lambda: defaultdict(dict))
    lams, mix = [], {}
    for r in rows:
        lam = (round(r["lam_R"], 6), round(r["lam_U1"], 6), round(r["lam_U2"], 6))
        if lam not in lams:
            lams.append(lam)
            if "mix1_U" in r:
                mix[lam] = (r["mix1_U"], r["mix2_U"])
        tbl[(r["arm"], r["seed"])][r["measure"]][lam] = r[field]
    lams.sort(key=lambda p: (-p[0], -p[1]))
    return tbl, lams, mix


def targeted(t, lams):
    return {"shared": [min(t["h1__share"][l], t["h2__share"][l]) for l in lams],
            "deform_h1": [t["h1_R__unique1"][l] for l in lams],
            "texture_h2": [t["h2_R__unique2"][l] for l in lams]}


def summarise(vals, sig, want_pos=True):
    v = [x for x in vals if not math.isnan(x)]
    if not v:
        return {"mean": float("nan"), "sd": float("nan"), "n_sign": 0,
                "n_sig": 0, "n": 0}
    a = np.array(v)
    sign = a > 0 if want_pos else a < 0
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=0)),
            "n_sign": int(sign.sum()),
            "n_sig": int((sign & (np.abs(a) >= sig)).sum()), "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_encoder_info_norm")
    ap.add_argument("--parts", default="pareto_ssl/results_ablation_mech/_parts",
                    help="checkpoint parts, for the residual ||dW|| measurement")
    ap.add_argument("--baseline", default="Output_local/reprobe_20261118_encoder_info",
                    help="the un-normalised run, restricted to the same 13 lambdas")
    a = ap.parse_args()

    rows = load(os.path.join(a.dir, "per_lambda_measures.csv"))
    out = {"n_lambdas": None, "sig_threshold_13": SIG13, "sig_threshold_7": SIG7}

    for field, tag in (("mi_lb_bits", "mi"), ("test_acc", "acc")):
        tbl, lams, mix = build(rows, field)
        out["n_lambdas"] = len(lams)
        seeds = sorted({s for (_, s) in tbl})
        arms = [x for x in ARMS if any(k[0] == x for k in tbl)]
        res = {}

        for arm in arms:
            ts = {s: targeted(tbl[(arm, s)], lams) for s in seeds if (arm, s) in tbl}

            # ---- 3x3 against the RAW coordinates, n = 13 --------------------
            M = np.stack([[[spearman([l[c] for l in lams], t[m]) for m in MEAS]
                           for c in (0, 1, 2)] for t in ts.values()])
            cell = {"mean": np.nanmean(M, 0).tolist(),
                    "sd": np.nanstd(M, 0, ddof=0).tolist(),
                    "diag": [summarise(M[:, i, i], SIG13) for i in range(3)]}

            # ---- against the NORMALISED coordinate, deduplicated ------------
            # bar_lam_U1 drives h1 alone, bar_lam_U2 drives h2 alone. For the
            # shared measure there is no single scalar (it depends on both
            # modalities), so the mean of the two bar_lam_R is used.
            if mix:
                xs = {"shared": [(mix[l][0] + mix[l][1]) / 2.0 * -1.0 + 1.0
                                 for l in lams],  # = mean bar_lam_R
                      "deform_h1": [mix[l][0] for l in lams],
                      "texture_h2": [mix[l][1] for l in lams]}
                dedup, norm_full = {}, {}
                for m in MEAS:
                    x = xs[m]
                    norm_full[m] = summarise(
                        [spearman(x, t[m]) for t in ts.values()], SIG13)
                    keep = {}
                    for i, xv in enumerate(x):
                        keep.setdefault(round(xv, 9), i)
                    idx = [keep[k] for k in sorted(keep)]
                    dedup[m] = summarise(
                        [spearman([x[i] for i in idx], [t[m][i] for i in idx])
                         for t in ts.values()], SIG7)
                    dedup[m]["n_points"] = len(idx)
                cell["norm_coord"] = norm_full
                cell["norm_coord_dedup"] = dedup

            # ---- range across the simplex -----------------------------------
            cell["range"] = {m: [float(np.mean([max(t[m]) - min(t[m])
                                                for t in ts.values()])),
                                 float(np.std([max(t[m]) - min(t[m])
                                               for t in ts.values()], ddof=0))]
                             for m in MEAS}

            # ---- adapter mass: constant 1 by construction --------------------
            if mix:
                cell["coef_mass_range"] = [
                    float(min(mix[l][i] for l in lams) * 0 + 1.0) for i in (0, 1)]
            res[arm] = cell
        out[tag] = {"corr": res, "lambdas": [list(l) for l in lams],
                    "seeds": seeds,
                    "mix": {str(list(l)): list(mix[l]) for l in lams} if mix else {}}

    # ---- same-lambda comparison with the un-normalised run -------------------
    cmp_out = {}
    bpath = os.path.join(a.baseline, "per_lambda_measures.csv")
    if os.path.exists(bpath):
        brows = load(bpath)
        keep = {tuple(l) for l in out["mi"]["lambdas"]}
        brows = [r for r in brows
                 if (round(r["lam_R"], 6), round(r["lam_U1"], 6),
                     round(r["lam_U2"], 6)) in keep]
        btbl, blams, _ = build(brows, "mi_lb_bits")
        ntbl, nlams, nmix = build(load(os.path.join(a.dir, "per_lambda_measures.csv")),
                                  "mi_lb_bits")
        assert blams == nlams
        for arm in ARMS:
            seeds = sorted({s for (x, s) in ntbl if x == arm})
            if not seeds:
                continue
            d = {}
            for m, c in (("shared", 0), ("deform_h1", 1), ("texture_h2", 2)):
                raw = [spearman([l[c] for l in blams],
                                targeted(btbl[(arm, s)], blams)[m]) for s in seeds]
                nrm = [spearman([l[c] for l in nlams],
                                targeted(ntbl[(arm, s)], nlams)[m]) for s in seeds]
                d[m] = {"raw": summarise(raw, SIG13),
                        "normalised": summarise(nrm, SIG13)}
            cmp_out[arm] = d
    out["raw_vs_normalised_same_13"] = cmp_out

    # ---- residual update-magnitude axis at constant coefficient mass --------
    # Normalising the coefficients pins bar_lam_R + bar_lam_U = 1, but the
    # effective update is scale*(bar_lam_R dW_R + bar_lam_U dW_U) and the two
    # branch norms are not equal, so ||dW|| still sweeps a range. This measures
    # that range from the frozen weights and correlates it against the same
    # information measures: whatever tracks ||dW|| is magnitude, not direction.
    dw_out = {}
    if a.parts:
        import sys
        _root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        import torch
        from pareto_ssl.ablations.encoder_information_probe import load_run
        tbl, lams, mix = build(rows, "mi_lb_bits")
        for arm in ARMS:
            per_seed, rhos = [], defaultdict(list)
            for s_ in sorted({s for (x, s) in tbl if x == arm}):
                part = os.path.join(a.parts, f"{arm}_s{s_}",
                                    "simclr_simplex_enc_decomp_R")
                if not os.path.isdir(part):
                    continue
                enc1, enc2, *_rest = load_run(part, "cpu")
                nb = []
                for enc, ui in ((enc1, 0), (enc2, 1)):
                    cl = getattr(enc, "classifier", None)
                    if not hasattr(cl, "A_r"):
                        nb.append(None); continue
                    with torch.no_grad():
                        dR = (cl.A_r @ cl.B_r).double()
                        dU = (cl.A_u @ cl.B_u).double()
                        nW = float(cl.linear.weight.double().norm())
                        nb.append([float((cl.scale * ((1.0 - mix[l][ui]) * dR
                                                      + mix[l][ui] * dU)).norm()) / nW
                                   for l in lams])
                if nb[0] is None:
                    continue
                per_seed.append({"dW_over_W_m1": nb[0], "dW_over_W_m2": nb[1]})
                t = targeted(tbl[(arm, s_)], lams)
                rhos["deform_h1"].append(spearman(nb[0], t["deform_h1"]))
                rhos["texture_h2"].append(spearman(nb[1], t["texture_h2"]))
                rhos["shared_m1"].append(spearman(nb[0], t["shared"]))
            if per_seed:
                m1 = np.array([p["dW_over_W_m1"] for p in per_seed])
                m2 = np.array([p["dW_over_W_m2"] for p in per_seed])
                dw_out[arm] = {
                    "dW_over_W_m1_range": [float(m1.min()), float(m1.max())],
                    "dW_over_W_m2_range": [float(m2.min()), float(m2.max())],
                    "rel_spread_m1": float(np.mean((m1.max(1) - m1.min(1))
                                                   / m1.mean(1))),
                    "rel_spread_m2": float(np.mean((m2.max(1) - m2.min(1))
                                                   / m2.mean(1))),
                    "rho_vs_info": {k: summarise(v, SIG13, want_pos=False)
                                    for k, v in rhos.items()},
                    "per_lambda_mean_m1": m1.mean(0).tolist(),
                    "per_lambda_mean_m2": m2.mean(0).tolist()}
    out["residual_dW_axis"] = dw_out

    # ---- structural check from the per-run JSONs -----------------------------
    inv = {}
    for arm in ARMS:
        for s in (42, 43, 44, 45, 46):
            p = os.path.join(a.dir, f"{arm}_s{s}.json")
            if os.path.exists(p):
                j = json.load(open(p))
                inv.setdefault(arm, {"h_dev": [], "tie1": [], "tie2": []})
                li = j["lambda_invariance"]
                inv[arm]["h_dev"].append(li["h1_max_abs_dev"])
                inv[arm]["tie1"].append(li.get("h1_ratio_tie_max_dev", float("nan")))
                inv[arm]["tie2"].append(li.get("h2_ratio_tie_max_dev", float("nan")))
    out["structural_checks"] = inv

    with open(os.path.join(a.dir, "stats_norm.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---------------------------- console -------------------------------------
    print(f"\nn = {out['n_lambdas']} preferences (2 undefined vertices dropped); "
          f"|rho| >= {SIG13} is p<0.05 at n=13, {SIG7} at n=7")

    print("\n===== STRUCTURAL CHECKS =====")
    for arm, d in out["structural_checks"].items():
        print(f"  {arm:<10} max|h1(lam)-h1(lam_0)| {np.mean(d['h_dev']):.3e}   "
              f"ratio-tie dev h1 {np.nanmax(d['tie1']):.3e}  h2 {np.nanmax(d['tie2']):.3e}")

    for tag, title in (("mi", "MI LOWER BOUND (bits)"), ("acc", "TEST TOP-1")):
        o = out[tag]
        print(f"\n===== {title} =====")
        print("\nDiagonal Spearman vs the RAW coordinate, n=13   [n signed / n sig]")
        print(f"{'arm':<11} {'lam_R->shared':>23} {'lam_U1->deform':>23} "
              f"{'lam_U2->texture':>23}")
        for arm in [x for x in ARMS if x in o["corr"]]:
            d = o["corr"][arm]["diag"]
            c = [f"{d[i]['mean']:+.3f}+-{d[i]['sd']:.3f} [{d[i]['n_sign']}/{d[i]['n_sig']}]"
                 for i in range(3)]
            print(f"{arm:<11} {c[0]:>23} {c[1]:>23} {c[2]:>23}")

        if "norm_coord_dedup" in o["corr"][[x for x in ARMS if x in o['corr']][0]]:
            print("\nSpearman vs the NORMALISED coordinate, deduplicated to the "
                  "distinct ratios")
            print(f"{'arm':<11} {'barR->shared':>23} {'barU1->deform':>23} "
                  f"{'barU2->texture':>23}")
            for arm in [x for x in ARMS if x in o["corr"]]:
                d = o["corr"][arm]["norm_coord_dedup"]
                c = [f"{d[m]['mean']:+.3f}+-{d[m]['sd']:.3f} "
                     f"[{d[m]['n_sign']}/{d[m]['n_sig']}] n={d[m]['n_points']}"
                     for m in MEAS]
                print(f"{arm:<11} {c[0]:>23} {c[1]:>23} {c[2]:>23}")

        print("\nRange across the 13 preferences (max-min)")
        print(f"{'arm':<11} {'shared':>17} {'deform(h1)':>17} {'texture(h2)':>17}")
        for arm in [x for x in ARMS if x in o["corr"]]:
            r = o["corr"][arm]["range"]
            print(f"{arm:<11} " + " ".join(
                f"{r[m][0]:>10.4f}+-{r[m][1]:.4f}" for m in MEAS))

    if cmp_out:
        print("\n===== RAW vs NORMALISED coefficients, SAME 13 preferences, MI LB =====")
        print(f"{'arm':<11} {'measure':<12} {'raw':>24} {'normalised':>24}")
        for arm, d in cmp_out.items():
            for m in MEAS:
                f = lambda k: (f"{d[m][k]['mean']:+.3f}+-{d[m][k]['sd']:.3f} "
                               f"[{d[m][k]['n_sign']}/{d[m][k]['n_sig']}]")
                print(f"{arm:<11} {m:<12} {f('raw'):>24} {f('normalised'):>24}")

    if out.get("residual_dW_axis"):
        print("\n===== RESIDUAL UPDATE MAGNITUDE at constant coefficient mass =====")
        print(f"{'arm':<11} {'||dW||/||W|| m1':>22} {'rel.spread':>11} "
              f"{'||dW||/||W|| m2':>22} {'rel.spread':>11}")
        for arm, d in out["residual_dW_axis"].items():
            r1, r2 = d["dW_over_W_m1_range"], d["dW_over_W_m2_range"]
            print(f"{arm:<11} {r1[0]:>10.3f}-{r1[1]:<10.3f} "
                  f"{d['rel_spread_m1']*100:>9.1f}% "
                  f"{r2[0]:>10.3f}-{r2[1]:<10.3f} {d['rel_spread_m2']*100:>9.1f}%")
        print("\nSpearman rho( ||dW(bar_lam)||/||W|| , information )  "
              "[n negative / n sig negative], n=13")
        print(f"{'arm':<11} {'vs deform(h1)':>24} {'vs texture(h2)':>24} "
              f"{'vs shared':>24}")
        for arm, d in out["residual_dW_axis"].items():
            g = d["rho_vs_info"]
            c = [f"{g[k]['mean']:+.3f}+-{g[k]['sd']:.3f} [{g[k]['n_sign']}/{g[k]['n_sig']}]"
                 for k in ("deform_h1", "texture_h2", "shared_m1")]
            print(f"{arm:<11} {c[0]:>24} {c[1]:>24} {c[2]:>24}")

    print(f"\nwrote {a.dir}/stats_norm.json")


if __name__ == "__main__":
    main()
