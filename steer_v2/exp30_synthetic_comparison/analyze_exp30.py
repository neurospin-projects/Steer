"""Exp30 analysis -- synthetic benchmark comparison (Phase 2). Reads the evaluation JSONs (eval_fixed_methods.py,
simplex_diagnostics.py, eval_adaptive_readout.py) and the checkpoint configs / manifests. Writes tables A-G.

MODELS (3 seeds each)
 Setting A -- native objectives (no benchmark-specific U1 mining)
   random            fresh AlexNets                                  (exp30 eval only)
   SimCLR, CLIP, GMC, CoMM, FactorCL (single vector), FactorCL-heads (oracle task heads)   V1 code, V2 data, 3,600 updates
   V1-STEER          exp29_cond_v1steer_native        (final-layer LoRA, unrestricted, V1 annealing, CLUB 0.5)
   Pref-indep        exp29_off_native_C               (plain, uniform weights = the FactorCL objective in V2 code)
   Matched-capacity  exp29_fixed_nativeexcl_C         (B_all adapters fixed at the centroid)
   Unrestricted      exp14_cond_d9600                 (B_all, PaLoRA, no routing)
   STEER V2 (native) exp27_cond_d9600excl             (B_all, exclusive routing)
 Setting B -- matched informative U1 positives (label-free residual-profile miner, unified multi-positive U1)
   SimCLR+mined      exp29_off_simclrmined_U1U2       (within-modal contrastive both modalities, no CLUB)
   FactorCL+mined    exp29_off_unifull_C   (= P_C)    (the FactorCL objective, uniform weights, mined U1)
   V1-STEER+mined    exp29_cond_v1steer_mined
   Matched-capacity  exp29_fixed_unifullexcl_C (= S_C)
   Unrestricted      exp27_cond_d9600unifull (= A2)
   STEER V2          exp27_cond_d9600unifullexcl (= D)
   (CLIP: no unique objective to receive positives; GMC / CoMM: positives are defined through the joint fusion of BOTH
    modalities' augmented views -- an extra M1-only partner has no counterpart in their objective. Not modified.)
 Controls: E3 adaptive read-out on the fixed encoders (Pref-indep, Matched-capacity; both settings); V1-style adaptive
   read-out on V1-STEER (historical).

PRESPECIFIED CRITERIA (2026-12-16, before any Exp30 result). Primary measures as in Exp28 / 29 (held-out):
 R1 = R<-M1 one-shot, R2 = R<-M2 one-shot, U1 = U1<-M1 full, U2 = U2<-M2 full; for a conditional model the value AT THE
 FACTOR'S OWN VERTEX, for a preference-independent model its single value. Within each setting:
  QUALITY-PRESERVING  STEER V2 >= (best preference-independent model in that setting) - tolerance for every measure
                      (R one-shot 5 pp, U 3 pp; seed-bootstrap mean difference)
  CONTROLLABLE        maximum vertex contrast M5 = own - min(other vertex) >= 10 pp AND path Spearman >= 0.8, per measure
  The headline claim "controllable accessibility without excessive quality loss" holds in a setting iff STEER V2 is
  QUALITY-PRESERVING and CONTROLLABLE on all four measures. Absolute superiority over competing methods is NOT required.

    python3 steer_v2/exp30_synthetic_comparison/analyze_exp30.py --fixed <dir> --diag <dir> [<dir> ...] --readout <dir> --ckpts <dir> --out <dir>
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

SEEDS = (42, 43, 44)
VX = {"R": "(1.000,0.000,0.000)", "U1": "(0.000,1.000,0.000)", "U2": "(0.000,0.000,1.000)"}
CENT, OFF = "(0.333,0.333,0.333)", "adapter_off"
MEAS = [("R1", "m1", "R", 1, 5), ("R2", "m2", "R", 1, 5), ("U1", "m1", "U1", 0, 3), ("U2", "m2", "U2", 0, 3)]
FIXED = {"A": [("random", "random"), ("SimCLR", "simclr_both"), ("CLIP", "clip"), ("GMC", "gmc"), ("CoMM", "comm"), ("FactorCL", "factorcl_heads")]}
SIMPLEX = {"A": [("Pref-indep", "exp29_off_native_C", "fixed"), ("Matched-capacity", "exp29_fixed_nativeexcl_C", "fixed"),
                 ("V1-STEER", "exp29_cond_v1steer_native", "cond"), ("Unrestricted", "exp14_cond_d9600", "cond"), ("STEER V2", "exp27_cond_d9600excl", "cond")],
           "B": [("SimCLR+mined", "exp29_off_simclrmined_U1U2", "fixed"), ("FactorCL+mined (P_C)", "exp29_off_unifull_C", "fixed"),
                 ("Matched-capacity (S_C)", "exp29_fixed_unifullexcl_C", "fixed"), ("V1-STEER+mined", "exp29_cond_v1steer_mined", "cond"),
                 ("Unrestricted (A2)", "exp27_cond_d9600unifull", "cond"), ("STEER V2 (D)", "exp27_cond_d9600unifullexcl", "cond")]}
RNG = np.random.default_rng(0)


def acc(r, pt, rep, fac, k, split="heldout"):
    rows = [x[split] for x in r["acc"].get(pt, []) if x["rep"] == rep and x["factor"] == fac and x["k"] == k]
    return 100 * float(np.mean(rows)) if rows else np.nan


def info(r, pt, rep, fac, cond=None, dec="mlp"):
    v = [x["I_LB"] for x in r["info"].get(pt, []) if x["rep"] == rep and x["factor"] == fac and x["cond"] == cond and x["decoder"] == dec]
    return float(v[0]) if v else np.nan


def own_point(r, fac):
    """the evaluation point a model is read at for factor fac: own vertex (conditional) / its single point (fixed)."""
    if "none" in r["acc"]:
        return "none"
    if r["diag"].get("arm") in ("fixed", "off"):
        return next(k for k in r["acc"] if k != OFF)
    return VX[fac]


def load_all(a):
    D = {}
    for s in SEEDS:
        for _, meth in FIXED["A"]:
            p = os.path.join(a.fixed, f"{meth}_s{s}.json")
            if os.path.exists(p):
                D.setdefault(meth, {})[s] = json.load(open(p))
        for st in SIMPLEX.values():
            for _, pre, _ in st:
                for d in a.diag:
                    p = os.path.join(d, f"{pre}_s{s}_cwes.json")
                    if os.path.exists(p):
                        D.setdefault(pre, {})[s] = json.load(open(p)); break
    return D


def ms(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return "–" if len(v) == 0 else f"{v.mean():.1f}" + (f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else "")


def boot(a_, b_):
    a_, b_ = np.asarray(a_, float), np.asarray(b_, float); a_, b_ = a_[~np.isnan(a_)], b_[~np.isnan(b_)]
    if not len(a_) or not len(b_):
        return np.nan, np.nan, np.nan
    bs = [RNG.choice(a_, len(a_)).mean() - RNG.choice(b_, len(b_)).mean() for _ in range(4000)]
    return a_.mean() - b_.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", required=True); ap.add_argument("--diag", nargs="+", required=True); ap.add_argument("--readout", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = load_all(a)
    rows = {"A": [(n, m, "fixed") for n, m in FIXED["A"]] + SIMPLEX["A"], "B": SIMPLEX["B"]}
    L = ["# EXP30 — synthetic benchmark comparison: competing methods, STEER controls and STEER V2 (Setting A native / Setting B matched positives)", "",
         "Held-out 3000 [test 200 in Table A]; 3 seeds (mean ± sd); conditional models read at each factor's own vertex; rules fixed before results.", "",
         "Models found: " + ", ".join(f"{k} {len(v)}" for k, v in D.items()), ""]
    # ---- Table A: absolute accessibility
    cols = [("R←M1", "m1", "R"), ("R←M2", "m2", "R"), ("R←fused", "cat", "R"), ("U1←M1", "m1", "U1"), ("U1←fused", "cat", "U1"), ("U2←M2", "m2", "U2"), ("U2←fused", "cat", "U2")]
    for st in ("A", "B"):
        L += [f"## Table A{st} — absolute factor accessibility (Setting {st}); k = 1 / 25 / full [test 200 full]", "",
              "| model | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for nm, key, kind in rows[st]:
            if key not in D:
                L.append(f"| {nm} | " + " | ".join("–" for _ in cols) + " |"); continue
            cells = []
            for cn, rep, fac in cols:
                rs = list(D[key].values())
                v = [ms([acc(r, own_point(r, fac), rep, fac, k) for r in rs]) for k in (1, 25, 0)]
                t = ms([acc(r, own_point(r, fac), rep, fac, 0, "test") for r in rs])
                cells.append(f"{v[0]} / {v[1]} / {v[2]} [{t}]")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
        # ---- Table B: information
        L += [f"## Table B{st} — information lower bounds (MLP decoder, bits; H(R) = 3.91, H(U) = 3.32)", "",
              "| model | I(R; M1) | I(R; M2) | I(R; fused) | I(U1; M1) | I(U2; M2) | I(U1; M1 ∣ R) | I(U2; M2 ∣ R) |", "|---|---|---|---|---|---|---|---|"]
        for nm, key, kind in rows[st]:
            if key not in D:
                continue
            rs = list(D[key].values())
            g = lambda rep, fac, cond=None: ms([info(r, own_point(r, fac), rep, fac, cond) for r in rs]).replace(".0 ±", " ±")   # noqa: E731
            L.append(f"| {nm} | {g('m1', 'R')} | {g('m2', 'R')} | {g('cat', 'R')} | {g('m1', 'U1')} | {g('m2', 'U2')} | {g('m1', 'U1', 'R')} | {g('m2', 'U2', 'R')} |")
        L.append("")
    # ---- Table C: controllability (conditional models)
    L += ["## Table C — preference controllability (conditional models; preference-independent models have none by construction)", "",
          "M2 adapter contribution = own − adapters off; M3 = own − centroid; M5 = own − min(other vertex); M6 = range over the preference points; ρ = mean path Spearman", "",
          "| setting | model | measure | own | M2 | M3 | M5 | M6 | ρ |", "|---|---|---|---|---|---|---|---|---|"]
    CTRL = {}
    for st in ("A", "B"):
        for nm, key, kind in SIMPLEX[st]:
            if kind != "cond" or key not in D:
                continue
            for mn, rep, fac, k, tol in MEAS:
                vals = defaultdict(list)
                for r in D[key].values():
                    own = acc(r, VX[fac], rep, fac, k)
                    oth = [acc(r, VX[g], rep, fac, k) for g in VX if g != fac]
                    prefs = [p for p, v in r["points"].items() if v["kind"] == "pref"]
                    pv = [acc(r, p, rep, fac, k) for p in prefs]
                    fi = ("R", "U1", "U2").index(fac); ts = (0, .25, .5, .75, 1)
                    pth = [tuple(t if g == fi else (1 - t) / 2 for g in range(3)) for t in ts]
                    key_ = lambda l: "(" + ",".join(f"{x:.3f}" for x in l) + ")"   # noqa: E731
                    rho = spearmanr(ts, [acc(r, key_(l), rep, fac, k) for l in pth]).correlation
                    vals["own"].append(own); vals["M2"].append(own - acc(r, OFF, rep, fac, k)); vals["M3"].append(own - acc(r, CENT, rep, fac, k))
                    vals["M5"].append(own - min(oth)); vals["M6"].append(max(pv) - min(pv)); vals["rho"].append(rho)
                CTRL[(st, nm, mn)] = vals
                L.append(f"| {st} | {nm} | {mn} | {ms(vals['own'])} | {ms(vals['M2'])} | {ms(vals['M3'])} | {ms(vals['M5'])} | {ms(vals['M6'])} | {np.nanmean(vals['rho']):+.2f} |")
    # ---- Table D: label efficiency
    L += ["", "## Table D — label efficiency: accuracy at k = 1 and 25 as a fraction of full-label accuracy (own point)", "",
          "| setting | model | R←M1 1 / 25 | U1←M1 1 / 25 | U2←M2 1 / 25 |", "|---|---|---|---|---|"]
    for st in ("A", "B"):
        for nm, key, kind in rows[st]:
            if key not in D:
                continue
            rs = list(D[key].values()); cells = []
            for rep, fac in (("m1", "R"), ("m1", "U1"), ("m2", "U2")):
                f_ = np.nanmean([acc(r, own_point(r, fac), rep, fac, 0) for r in rs])
                cells.append(" / ".join(f"{np.nanmean([acc(r, own_point(r, fac), rep, fac, k) for r in rs]) / f_:.2f}" for k in (1, 25)))
            L.append(f"| {st} | {nm} | " + " | ".join(cells) + " |")
    # ---- E3 adaptive read-out
    L += ["", "## Table E3 — adaptive read-out (V1 `dim`) on fixed encoders vs STEER V2's conditional encoder (fixed-dimensional h)", "",
          "Own-vertex accuracy through the read-out; M5-style contrast own − min(other vertex) of the read-out representation.", "",
          "| model | R own / contrast | U1 own / contrast | U2 own / contrast |", "|---|---|---|---|"]
    for f in sorted(glob.glob(os.path.join(a.readout, "*_readout.json"))):
        name = os.path.basename(f).rsplit("_s4", 1)[0]
        CTRL.setdefault(("E3", name), []).append(json.load(open(f)))
    for (tag, name), rs in sorted((k, v) for k, v in CTRL.items() if k[0] == "E3"):
        cells = []
        for fac in ("R", "U1", "U2"):
            k = 1 if fac == "R" else 0
            own = [acc(r, VX[fac], "z", fac, k) for r in rs]
            con = [acc(r, VX[fac], "z", fac, k) - min(acc(r, VX[g], "z", fac, k) for g in VX if g != fac) for r in rs]
            cells.append(f"{ms(own)} / {ms(con)}")
        L.append(f"| {name} (read-out, n={len(rs)}) | " + " | ".join(cells) + " |")
    # ---- Table F: cost
    L += ["", "## Table F — training cost and parameters (actual)", "", "| model | minutes per run | GPU-hours (3 seeds) | trainable parameters | models needed for the 3 vertices + centroid |", "|---|---|---|---|---|"]
    for st in ("A", "B"):
        for nm, key, kind in rows[st]:
            mins, npar = [], None
            for s in SEEDS:
                for root in a.ckpts:
                    for cand in (os.path.join(root, f"{key}_s{s}", "config.json"), os.path.join(root, f"{key}_s{s}", "manifest.json")):
                        if os.path.exists(cand):
                            c = json.load(open(cand)); mins.append(c.get("minutes", np.nan))
                            if "n_params" in c:
                                npar = sum(v for k_, v in c["n_params"].items() if not k_.startswith("club"))
                            elif "params_per_file" in c:
                                npar = sum(c["params_per_file"].values())
            if mins:
                L.append(f"| {nm} ({st}) | {np.nanmean(mins):.0f} | {np.nansum(mins) / 60:.1f} | {npar:,} | {'1' if kind == 'cond' else '4'} |" if npar else f"| {nm} ({st}) | {np.nanmean(mins):.0f} | {np.nansum(mins) / 60:.1f} | – | – |")
    # ---- criteria
    L += ["", "## Prespecified criteria", ""]
    for st, steer in (("A", "STEER V2"), ("B", "STEER V2 (D)")):
        key = dict((n, k) for n, k, _ in SIMPLEX[st])[steer]
        if key not in D:
            L.append(f"- Setting {st}: STEER V2 missing — incomplete"); continue
        indep = [(n, k) for n, k, kind in rows[st] if kind == "fixed" and k in D and n != "random"]
        qual, ctrl, cells = True, True, []
        for mn, rep, fac, k, tol in MEAS:
            sv = [acc(r, VX[fac], rep, fac, k) for r in D[key].values()]
            best = max(indep, key=lambda t: np.nanmean([acc(r, own_point(r, fac), rep, fac, k) for r in D[t[1]].values()]))
            bv = [acc(r, own_point(r, fac), rep, fac, k) for r in D[best[1]].values()]
            d, lo, hi = boot(sv, bv)
            q = d >= -tol; qual = qual and q
            cv = CTRL.get((st, steer, mn), {})
            c = cv and np.nanmean(cv["M5"]) >= 10 and np.nanmean(cv["rho"]) >= 0.8; ctrl = ctrl and bool(c)
            cells.append(f"{mn}: STEER − best fixed ({best[0]}) {d:+.1f} [{lo:+.1f}, {hi:+.1f}] → {'ok' if q else 'LOSS'}; M5 {np.nanmean(cv.get('M5', [np.nan])):+.1f}, ρ {np.nanmean(cv.get('rho', [np.nan])):+.2f} → {'ok' if c else 'NO'}")
        L += [f"### Setting {st}", ""] + [f"- {c}" for c in cells] + ["", f"- **QUALITY-PRESERVING: {'YES' if qual else 'NO'}; CONTROLLABLE: {'YES' if ctrl else 'NO'} → headline claim {'HOLDS' if qual and ctrl else 'does NOT hold'} in Setting {st}**", ""]
    open(os.path.join(a.out, "EXP30_tables_synthetic_comparison.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-30:])); print("->", a.out)


if __name__ == "__main__":
    main()
