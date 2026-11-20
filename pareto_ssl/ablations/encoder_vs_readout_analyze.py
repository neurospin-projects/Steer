#!/usr/bin/env python3
"""Analysis of encoder_vs_readout_preference.py.

Step 1 (encoder preference == readout preference) is validated against the
STORED results_readout_dim.json of the same checkpoints, per seed, before
anything is interpreted. Step 2 pins the readout at the task's own vertex and
sweeps the encoder; the question is whether each factor peaks at its own
ENCODER preference once the readout can no longer move.

Also tests the reviewer's adapter-magnitude hypothesis explicitly. Modality m's
LoRA pair receives (lam_R, lam_U_m); at the OPPOSITE modality's vertex both
coefficients are exactly 0, so that encoder reduces to its base weights. If
unique information is destroyed by adaptation rather than steered by it, step-2
accuracy must fall with that modality's total coefficient mass.
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np

TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
CO = {"share": 0, "unique1": 1, "unique2": 2}
MASS = {"share": None, "unique1": "mass_m1", "unique2": "mass_m2"}
VX = {"share": (1., 0., 0.), "unique1": (0., 1., 0.), "unique2": (0., 0., 1.)}
STORED = ("pareto_ssl/results_corr_sweep/_parts/"
          "corr00_simclr_simplex_enc_decomp_R_s{s}_lc05/results_readout_dim.json")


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
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_encvsro_reported_scale")
    ap.add_argument("--paper-draw", type=int, default=42,
                    help="the single subsample seed the reported numbers used")
    ap.add_argument("--groups", default="",
                    help="comma-separated run-label prefixes to analyse "
                         "separately (e.g. neither,loss_only,lora_only,full). "
                         "Empty = treat every run as a seed of one family.")
    ap.add_argument("--validate-stored", default="1",
                    help="0 to skip the comparison against the reported "
                         "results_readout_dim.json (only the M=15 family has it "
                         "under the STORED path this script knows)")
    a = ap.parse_args()
    all_rows = list(csv.DictReader(open(os.path.join(a.dir, "enc_vs_readout.csv"))))
    groups = [g for g in a.groups.split(",") if g] or [None]
    for g in groups:
        rows = ([r for r in all_rows if r["run"].rsplit("_s", 1)[0] == g]
                if g else all_rows)
        if not rows:
            print(f"[skip] no rows for group {g!r}"); continue
        if g:
            print(f"\n\n{'#'*100}\n### ARM: {g}\n{'#'*100}")
        analyse(rows, a, tag_suffix=("" if g is None else f"_{g}"),
                validate=(a.validate_stored == "1" and g is None))


def analyse(rows, a, tag_suffix="", validate=True):
    for r in rows:
        for k in ("enc_R", "enc_U1", "enc_U2", "ro_R", "ro_U1", "ro_U2",
                  "test_acc", "mass_m1", "mass_m2", "enc_adapter_scale"):
            if k in r:
                r[k] = float(r[k])
        r["subsample_seed"] = int(r["subsample_seed"])
    scales = sorted({r["enc_adapter_scale"] for r in rows if "enc_adapter_scale" in r})
    runs = sorted({r["run"] for r in rows})
    draws = sorted({r["subsample_seed"] for r in rows})
    print(f"rows {len(rows)}   runs {runs}   draws {draws}")
    print(f"encoder adapter forward scale in this file: {scales}")

    # built from step 1 only: step 3 pins the encoder OUTSIDE the grid (centroid),
    # so including its rows would add a 16th, non-grid encoder point.
    grid = []
    for r in rows:
        if r["step"] != "step1_coupled":
            continue
        p = (r["enc_R"], r["enc_U1"], r["enc_U2"])
        if p not in grid:
            grid.append(p)
    grid.sort(key=lambda p: (-p[0], -p[1]))

    def pick(step, run, task, draw=None):
        """accuracy over `grid`, averaged over draws unless one is named"""
        acc = {}
        for r in rows:
            if r["step"] != step or r["run"] != run or r["task"] != task:
                continue
            if draw is not None and r["subsample_seed"] != draw:
                continue
            acc.setdefault((r["enc_R"], r["enc_U1"], r["enc_U2"]), []).append(r["test_acc"])
        return np.array([np.mean(acc[p]) * 100 for p in grid])

    # ---------------- step 1 vs the stored reported curve ------------------
    if not validate:
        val = {}
        print("\n(step-1 validation against a stored reported curve skipped for "
              "this group: no such file under the M=15 reported path)")
    if validate:
      print("\n=== STEP 1 vs the STORED results_readout_dim.json, per seed "
          "(draw 42 = the original procedure) ===")
      print(f"  {'seed':<7}{'task':<13}{'mean|Δ| pp':>12}{'max|Δ| pp':>12}"
            f"{'n exact /15':>13}{'Spearman':>10}")
      val = {}
      for run in runs:
        s = int(run.split("_s")[-1])
        d = json.load(open(STORED.format(s=s)))
        c = d[list(d)[0]]["curve"]
        pr = [tuple(x) for x in c["preferences"]]
        for t in TASKS:
            st = np.array([c[t][pr.index(p)] for p in grid]) * 100
            mi = pick("step1_coupled", run, t, draw=a.paper_draw)
            dd = mi - st
            val[(run, t)] = dict(mean_abs=float(np.abs(dd).mean()),
                                 max_abs=float(np.abs(dd).max()),
                                 n_exact=int((np.abs(dd) < 5e-3).sum()),
                                 spearman=spear(mi, st))
            print(f"  {s:<7}{TNICE[t]:<13}{np.abs(dd).mean():>12.3f}"
                  f"{np.abs(dd).max():>12.3f}{int((np.abs(dd)<5e-3).sum()):>13d}"
                  f"{spear(mi,st):>+10.3f}")

    # ---------------- step 1 vs step 2 ------------------------------------
    out = {"validation": {f"{k[0]}|{k[1]}": v for k, v in val.items()},
           "adapter_scale": scales, "grid": [list(p) for p in grid]}
    for tag, draw in (("draw-averaged", None), (f"paper draw {a.paper_draw}", a.paper_draw)):
        print(f"\n{'='*100}\nSTEP 1 (coupled) vs STEP 2 (readout pinned at the task's "
              f"own vertex, encoder swept)   [{tag}]\n{'='*100}")
        print(f"  {'task':<13}{'step':<8}{'peak λ':>22}{'peak':>8}"
              f"{'at own enc vertex':>20}{'range pp':>10}{'Pearson':>20}{'Spearman':>20}")
        blk = {}
        for t in TASKS:
            for step in ("step1_coupled", "step2_readout_pinned"):
                per = np.stack([pick(step, run, t, draw) for run in runs])
                m = per.mean(0)
                co = [p[CO[t]] for p in grid]
                pe = [pear(co, per[i]) for i in range(len(runs))]
                sp = [spear(co, per[i]) for i in range(len(runs))]
                iv = grid.index(VX[t]); ib = int(np.argmax(m))
                blk[(t, step)] = dict(
                    mean=m.tolist(), peak_pref=list(grid[ib]), peak=float(m[ib]),
                    own_vertex=float(m[iv]),
                    own_vertex_sd=float(per[:, iv].std(ddof=1)),
                    rng=float(m.max() - m.min()),
                    pearson=[float(np.mean(pe)), float(np.std(pe, ddof=1)),
                             int(sum(1 for v in pe if v > 0))],
                    spearman=[float(np.mean(sp)), float(np.std(sp, ddof=1)),
                              int(sum(1 for v in sp if v > 0))])
                b = blk[(t, step)]
                print(f"  {TNICE[t]:<13}{step.split('_')[0]:<8}"
                      f"{str(tuple(round(x,2) for x in grid[ib])):>22}{b['peak']:>8.2f}"
                      f"{b['own_vertex']:>14.2f}±{b['own_vertex_sd']:.2f}"
                      f"{b['rng']:>10.2f}"
                      f"{np.mean(pe):>+14.3f}±{np.std(pe,ddof=1):.3f}[{b['pearson'][2]}/5]"
                      f"{np.mean(sp):>+14.3f}±{np.std(sp,ddof=1):.3f}[{b['spearman'][2]}/5]")
            print()
        out[f"blocks_{tag}"] = {f"{k[0]}|{k[1]}": v for k, v in blk.items()}

        # -------- reviewer's adapter-magnitude hypothesis ------------------
        print(f"  ADAPTER-MAGNITUDE HYPOTHESIS, step 2 only. Modality m's LoRA pair "
              f"gets (λ_R, λ_U_m);\n  at the opposite vertex BOTH are 0 and that "
              f"encoder is its base weights. Negative ρ = adaptation DESTROYS it.")
        print(f"  {'task':<13}{'mass':<10}{'Pearson(mass, acc)':>26}"
              f"{'Spearman':>26}{'acc @ mass=0':>14}{'acc @ mass=1':>14}")
        am = {}
        for t in TASKS:
            if MASS[t] is None:
                continue
            mv = np.array([p[0] + p[CO[t]] for p in grid])
            per = np.stack([pick("step2_readout_pinned", run, t, draw) for run in runs])
            pe = [pear(mv, per[i]) for i in range(len(runs))]
            sp = [spear(mv, per[i]) for i in range(len(runs))]
            m0 = float(per.mean(0)[mv == 0].mean()); m1 = float(per.mean(0)[mv == 1].mean())
            am[t] = dict(pearson=[float(np.mean(pe)), float(np.std(pe, ddof=1)),
                                  int(sum(1 for v in pe if v < 0))],
                         spearman=[float(np.mean(sp)), float(np.std(sp, ddof=1)),
                                   int(sum(1 for v in sp if v < 0))],
                         acc_mass0=m0, acc_mass1=m1)
            print(f"  {TNICE[t]:<13}{MASS[t]:<10}"
                  f"{np.mean(pe):>+18.3f}±{np.std(pe,ddof=1):.3f}"
                  f"[{sum(1 for v in pe if v<0)}/5 neg]"
                  f"{np.mean(sp):>+18.3f}±{np.std(sp,ddof=1):.3f}"
                  f"[{sum(1 for v in sp if v<0)}/5 neg]"
                  f"{m0:>14.2f}{m1:>14.2f}")
        out[f"adapter_mass_{tag}"] = am

    # ---------------- per-preference tables -------------------------------
    recs = []
    for t in TASKS:
        for p in grid:
            r = {"task": TNICE[t], "enc_R": p[0], "enc_U1": p[1], "enc_U2": p[2],
                 "readout_pinned_at": str(VX[t]),
                 "mass_m1": p[0] + p[1], "mass_m2": p[0] + p[2]}
            for step, tag in (("step1_coupled", "step1"),
                              ("step2_readout_pinned", "step2")):
                for lbl, draw in (("avg10", None), ("draw42", a.paper_draw)):
                    per = np.stack([pick(step, run, t, draw) for run in runs])
                    i = grid.index(p)
                    r[f"{tag}_{lbl}_mean"] = round(float(per[:, i].mean()), 2)
                    r[f"{tag}_{lbl}_sd"] = round(float(per[:, i].std(ddof=1)), 2)
            recs.append(r)
    with open(os.path.join(a.dir,
              f"per_preference_step1_step2{tag_suffix}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader(); w.writerows(recs)
    json.dump(out, open(os.path.join(a.dir, f"stats{tag_suffix}.json"), "w"), indent=1)
    print(f"\n-> {a.dir}/stats{tag_suffix}.json"
          f"\n-> {a.dir}/per_preference_step1_step2{tag_suffix}.csv")


if __name__ == "__main__":
    main()
