#!/usr/bin/env python3
"""The reported Trifeature landscape, with correlations and direction of change.

Reads the STORED `results_readout_dim.json` of the five reported M=15
checkpoints -- the exact files Table 1 was built from, verified bit-identical to
a local re-run of `benchmark.probe_lambda_cond` (pipeline_audit.py part A).
Nothing is recomputed, so nothing can drift.

Reported per preference coordinate c and its target factor:
  Pearson r and Spearman rho across the 15 operating points, within a seed
  the monotone direction (per-level means along the coordinate)
  accuracy at the coordinate's own vertex vs the opposite vertices
  the full off-diagonal 3x3, because a steering claim needs the off-diagonal to
  be negative, not merely the diagonal positive
"""
import argparse, csv, json, os
import numpy as np

TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
CO = {"share": 0, "unique1": 1, "unique2": 2}
CNAME = ["lam_R", "lam_U1", "lam_U2"]
VX = {"share": (1., 0., 0.), "unique1": (0., 1., 0.), "unique2": (0., 0., 1.)}
FAMILIES = {
    "reported_m15": ("pareto_ssl/results_corr_sweep/_parts/"
                     "corr00_simclr_simplex_enc_decomp_R_s{s}_lc05"),
    "abl_full_m5": "pareto_ssl/results_ablation_mech/_parts/full_s{s}",
    "abl_lora_only_m5": "pareto_ssl/results_ablation_mech/_parts/lora_only_s{s}",
    "abl_loss_only_m5": "pareto_ssl/results_ablation_mech/_parts/loss_only_s{s}",
    "abl_neither_m5": "pareto_ssl/results_ablation_mech/_parts/neither_s{s}",
}
SEEDS = [42, 43, 44, 45, 46]


def pear(x, y):
    x = np.asarray(x, float) - np.mean(x); y = np.asarray(y, float) - np.mean(y)
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 0 else float("nan")


def spear(x, y):
    def rk(v):
        v = np.asarray(v, float); o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v)); r[o] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            m = v == u
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    return pear(rk(x), rk(y))


def load(fam):
    out = {}
    for s in SEEDS:
        p = os.path.join(FAMILIES[fam].format(s=s), "results_readout_dim.json")
        d = json.load(open(p)); k = list(d)[0]; c = d[k]["curve"]
        # older writer omits the field; the filename plus pipeline_audit part A
        # (bit-identical to a local readout="dim" re-run) is the evidence.
        assert d[k].get("readout") in ("dim", None), p
        prefs = [tuple(x) for x in c["preferences"]]
        out[s] = (prefs, {t: np.asarray(c[t], float) * 100 for t in TASKS})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Output_local/reprobe_20261118_audit")
    ap.add_argument("--families", default=",".join(FAMILIES))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, rows = {}, []

    for fam in a.families.split(","):
        D = load(fam)
        prefs = D[SEEDS[0]][0]
        res[fam] = {}
        print(f"\n{'='*104}\n{fam}   (dim readout, 1-shot, CoMM/data/tri15_corr00, "
              f"{len(prefs)} preferences, {len(SEEDS)} seeds)\n{'='*104}")

        # ---- diagonal: coordinate c vs its own factor --------------------
        print(f"\n  DIAGONAL: does lam_c track factor c?   "
              f"[n of 5 seeds positive / n with |r|>0.521 (p<.05, n=15)]")
        print(f"  {'target':<13}{'coord':<8}{'Pearson r':>22}{'Spearman rho':>22}"
              f"{'range pp':>12}{'own vertex':>13}{'mean other 2 vx':>17}")
        for t in TASKS:
            pe, sp, rg, vo, vother = [], [], [], [], []
            for s in SEEDS:
                pr, acc = D[s]; y = acc[t]
                co = [p[CO[t]] for p in pr]
                pe.append(pear(co, y)); sp.append(spear(co, y)); rg.append(y.max() - y.min())
                vo.append(y[pr.index(VX[t])])
                vother.append(np.mean([y[pr.index(VX[u])] for u in TASKS if u != t]))
            f = lambda v: (np.mean(v), np.std(v, ddof=1))
            res[fam][t] = dict(pearson=f(pe), spearman=f(sp), rng=f(rg),
                               own_vertex=f(vo), other_vertices=f(vother),
                               n_pos=int(sum(1 for v in pe if v > 0)),
                               n_sig=int(sum(1 for v in pe if v > 0.521)))
            print(f"  {TNICE[t]:<13}{CNAME[CO[t]]:<8}"
                  f"{np.mean(pe):>+10.3f}±{np.std(pe,ddof=1):.3f}"
                  f"[{sum(1 for v in pe if v>0)}/{sum(1 for v in pe if v>0.521)}]"
                  f"{np.mean(sp):>+12.3f}±{np.std(sp,ddof=1):.3f}"
                  f"[{sum(1 for v in sp if v>0)}/{sum(1 for v in sp if v>0.521)}]"
                  f"{np.mean(rg):>12.2f}"
                  f"{np.mean(vo):>8.2f}±{np.std(vo,ddof=1):.2f}"
                  f"{np.mean(vother):>12.2f}±{np.std(vother,ddof=1):.2f}")

        # ---- monotone direction: mean accuracy at each level of the coord --
        print(f"\n  DIRECTION OF CHANGE: seed-mean accuracy at each level of the "
              f"coordinate (levels 0 .. 1)")
        levels = sorted({p[0] for p in prefs})
        for t in TASKS:
            per = []
            for lv in levels:
                idx = [i for i, p in enumerate(prefs) if abs(p[CO[t]] - lv) < 1e-9]
                v = np.mean([np.mean(D[s][1][t][idx]) for s in SEEDS])
                per.append(v)
            mono = all(per[i + 1] >= per[i] for i in range(len(per) - 1))
            print(f"    {TNICE[t]:<13}{CNAME[CO[t]]:<8}" +
                  "  ".join(f"{lv:.2f}:{v:6.2f}" for lv, v in zip(levels, per)) +
                  f"   monotone_increasing={mono}   total rise {per[-1]-per[0]:+.2f} pp")
            res[fam].setdefault("levels", {})[t] = dict(levels=levels, means=per,
                                                        monotone=bool(mono))

        # ---- full 3x3 ----------------------------------------------------
        print(f"\n  FULL 3x3 Pearson r (rows = coordinate, cols = factor); the claim "
              f"needs a positive DIAGONAL and negative off-diagonal")
        print(f"  {'':<10}" + "".join(f"{TNICE[t]:>22}" for t in TASKS))
        M = np.zeros((3, 3)); S = np.zeros((3, 3))
        for ci in range(3):
            cells = []
            for tj, t in enumerate(TASKS):
                v = [pear([p[ci] for p in D[s][0]], D[s][1][t]) for s in SEEDS]
                M[ci, tj], S[ci, tj] = np.mean(v), np.std(v, ddof=1)
                cells.append(f"{np.mean(v):+.3f}±{np.std(v,ddof=1):.3f}"
                             f"[{sum(1 for x in v if x>0)}/5]")
            print(f"  {CNAME[ci]:<10}" + "".join(f"{c:>22}" for c in cells))
        res[fam]["corr3x3_mean"] = M.tolist(); res[fam]["corr3x3_sd"] = S.tolist()

        # ---- per-preference table ----------------------------------------
        for i, p in enumerate(prefs):
            r = {"family": fam, "lam_R": p[0], "lam_U1": p[1], "lam_U2": p[2]}
            for t in TASKS:
                v = [D[s][1][t][i] for s in SEEDS]
                r[f"{TNICE[t]}_mean"] = round(float(np.mean(v)), 2)
                r[f"{TNICE[t]}_sd"] = round(float(np.std(v, ddof=1)), 2)
            rows.append(r)

    with open(os.path.join(a.out, "reported_landscape_per_preference.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    json.dump(res, open(os.path.join(a.out, "reported_landscape_stats.json"), "w"),
              indent=1)
    print(f"\n-> {a.out}/reported_landscape_stats.json")
    print(f"-> {a.out}/reported_landscape_per_preference.csv")


if __name__ == "__main__":
    main()
