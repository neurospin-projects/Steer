#!/usr/bin/env python3
"""Analysis of readout_information_probe.py — the information-level statement.

Reports I_LB(z(lambda); Y) = H(Y) - CE_test in BITS, not accuracy, against the
preference coordinate that is supposed to control it. A rise in a lower bound is
positive evidence that the information is present and linearly reachable; a fall
is only evidence that a linear decoder cannot reach it, so both the bound and the
accuracy are printed side by side.
"""
import argparse, csv, json, os
import numpy as np

TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
CO = {"share": 0, "unique1": 1, "unique2": 2}
CN = ["lam_R", "lam_U1", "lam_U2"]
VX = {"share": (1., 0., 0.), "unique1": (0., 1., 0.), "unique2": (0., 0., 1.)}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_readout_information")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.dir, "readout_information.csv"))))
    for r in rows:
        for k in ("lam_R", "lam_U1", "lam_U2", "H_bits", "test_acc",
                  "test_ce_bits", "mi_lb_bits", "enc_adapter_scale"):
            r[k] = float(r[k])
    runs = sorted({r["run"] for r in rows})
    grid = []
    for r in rows:
        p = (r["lam_R"], r["lam_U1"], r["lam_U2"])
        if p not in grid:
            grid.append(p)
    grid.sort(key=lambda p: (-p[0], -p[1]))
    print(f"rows {len(rows)}   runs {runs}   grid {len(grid)}   "
          f"adapter scale {sorted({r['enc_adapter_scale'] for r in rows})}")
    H = {t: np.mean([r["H_bits"] for r in rows if r["task"] == t]) for t in TASKS}
    print("label entropy H(Y) on test: " + "  ".join(
        f"{TNICE[t]} {H[t]:.3f} b" for t in TASKS))
    n_tr = sorted({int(r["n_train"]) for r in rows})
    print(f"probe fit on {n_tr} training pairs (FULL supervision), C on val, "
          f"reported on test")

    def vec(run, task, field):
        d = {(r["lam_R"], r["lam_U1"], r["lam_U2"]): r[field] for r in rows
             if r["run"] == run and r["task"] == task}
        return np.array([d[p] for p in grid])

    out = {}
    for field, unit, nice in (("mi_lb_bits", "bits", "I_LB = H(Y) − CE_test"),
                              ("test_acc", "pp", "test accuracy")):
        sc = 100.0 if field == "test_acc" else 1.0
        print(f"\n{'='*112}\n{nice}  — diagonal: does lam_c raise factor c?\n{'='*112}")
        print(f"  {'target':<13}{'coord':<8}{'Pearson':>22}{'Spearman':>22}"
              f"{'range':>11}{'own vertex':>14}{'other 2 vx':>14}")
        out[field] = {}
        for t in TASKS:
            pe, sp, rg, vo, vo2 = [], [], [], [], []
            for run in runs:
                y = vec(run, t, field) * sc
                co = [p[CO[t]] for p in grid]
                pe.append(pear(co, y)); sp.append(spear(co, y))
                rg.append(y.max() - y.min()); vo.append(y[grid.index(VX[t])])
                vo2.append(np.mean([y[grid.index(VX[u])] for u in TASKS if u != t]))
            out[field][t] = dict(
                pearson=[float(np.mean(pe)), float(np.std(pe, ddof=1)),
                         int(sum(1 for v in pe if v > 0.521))],
                spearman=[float(np.mean(sp)), float(np.std(sp, ddof=1)),
                          int(sum(1 for v in sp if v > 0.521))],
                rng=[float(np.mean(rg)), float(np.std(rg, ddof=1))],
                own_vertex=[float(np.mean(vo)), float(np.std(vo, ddof=1))],
                other_vertices=[float(np.mean(vo2)), float(np.std(vo2, ddof=1))])
            print(f"  {TNICE[t]:<13}{CN[CO[t]]:<8}"
                  f"{np.mean(pe):>+14.3f}±{np.std(pe,ddof=1):.3f}"
                  f"[{sum(1 for v in pe if v>0.521)}/5]"
                  f"{np.mean(sp):>+14.3f}±{np.std(sp,ddof=1):.3f}"
                  f"[{sum(1 for v in sp if v>0.521)}/5]"
                  f"{np.mean(rg):>11.3f}"
                  f"{np.mean(vo):>8.3f}±{np.std(vo,ddof=1):.3f}"
                  f"{np.mean(vo2):>8.3f}±{np.std(vo2,ddof=1):.3f}")

        print(f"\n  direction of change: seed-mean at each level of the coordinate")
        levels = sorted({p[0] for p in grid})
        for t in TASKS:
            per = []
            for lv in levels:
                idx = [i for i, p in enumerate(grid) if abs(p[CO[t]] - lv) < 1e-9]
                per.append(np.mean([np.mean(vec(run, t, field)[idx]) * sc
                                    for run in runs]))
            mono = all(per[i + 1] >= per[i] for i in range(len(per) - 1))
            print(f"    {TNICE[t]:<13}{CN[CO[t]]:<8}"
                  + "  ".join(f"{lv:.2f}:{v:7.3f}" for lv, v in zip(levels, per))
                  + f"   monotone↑={mono}   rise {per[-1]-per[0]:+.3f} {unit}")
            out[field].setdefault("levels", {})[t] = dict(levels=levels, means=per,
                                                          monotone=bool(mono))

        print(f"\n  full 3×3 ({unit}, Pearson r)")
        print(f"  {'':<10}" + "".join(f"{TNICE[t]:>22}" for t in TASKS))
        M = np.zeros((3, 3)); S = np.zeros((3, 3))
        for ci in range(3):
            cells = []
            for tj, t in enumerate(TASKS):
                v = [pear([p[ci] for p in grid], vec(run, t, field)) for run in runs]
                M[ci, tj], S[ci, tj] = np.mean(v), np.std(v, ddof=1)
                cells.append(f"{np.mean(v):+.3f}±{np.std(v,ddof=1):.3f}"
                             f"[{sum(1 for x in v if x>0)}/5]")
            print(f"  {CN[ci]:<10}" + "".join(f"{c:>22}" for c in cells))
        out[field]["corr3x3_mean"] = M.tolist()
        out[field]["corr3x3_sd"] = S.tolist()

    # per-preference table
    recs = []
    for p in grid:
        r = {"lam_R": p[0], "lam_U1": p[1], "lam_U2": p[2]}
        for t in TASKS:
            for field, tag in (("mi_lb_bits", "I_LB_bits"), ("test_acc", "acc_pp")):
                sc = 100.0 if field == "test_acc" else 1.0
                v = [vec(run, t, field)[grid.index(p)] * sc for run in runs]
                r[f"{TNICE[t]}_{tag}_mean"] = round(float(np.mean(v)), 4)
                r[f"{TNICE[t]}_{tag}_sd"] = round(float(np.std(v, ddof=1)), 4)
        recs.append(r)
    with open(os.path.join(a.dir, "per_preference_information.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader(); w.writerows(recs)
    out["H_bits"] = H
    json.dump(out, open(os.path.join(a.dir, "stats.json"), "w"), indent=1,
              default=float)
    print(f"\n-> {a.dir}/stats.json\n-> {a.dir}/per_preference_information.csv")


if __name__ == "__main__":
    main()
