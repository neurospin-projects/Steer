#!/usr/bin/env python3
"""Experiments 1-3 on the cells written by mosei_readout_mechanism.py.

Nothing is recomputed from checkpoints here; every number comes from the CSV.
Preference selection is ALWAYS on the validation columns (val_acc), and the
consensus rule is imported from consensus_pick.py rather than reimplemented.
Test columns are only ever read AFTER a preference has been fixed on validation.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "pareto_ssl", "multibench"))
from consensus_pick import consensus                                   # noqa: E402

RO_NICE = {"dim": "adaptive dim@64", "none": "concat 192 (fixed)",
           "dim_uniform": "equal dim@64 (fixed)", "head_R": "head R only@64",
           "head_U1": "head U1 only@64", "head_U2": "head U2 only@64"}
FIXED = ["none", "dim_uniform", "head_R", "head_U1", "head_U2"]


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rank(v):
    v = np.asarray(v, float)
    o = np.argsort(-v, kind="mergesort")
    r = np.empty(len(v), float)
    r[o] = np.arange(1, len(v) + 1)
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return pearson(rank(x), rank(y))


def load(paths):
    rows = []
    for p in paths:
        for r in csv.DictReader(open(p)):
            for k in ("enc_R", "enc_U1", "enc_U2", "ro_R", "ro_U1", "ro_U2",
                      "val_acc", "val_bacc", "val_nn", "test_acc", "test_nn",
                      "test_auc", "test_bacc", "enc_adapter_scale"):
                if r.get(k) not in (None, "", "None"):
                    r[k] = float(r[k])
                else:
                    r[k] = float("nan")
            r["seed"] = int(r["seed"])
            r["dim"] = int(r["dim"])
            r["enc"] = (round(r["enc_R"], 6), round(r["enc_U1"], 6), round(r["enc_U2"], 6))
            r["ro"] = (round(r["ro_R"], 6), round(r["ro_U1"], 6), round(r["ro_U2"], 6))
            rows.append(r)
    return rows


def grid_of(rows):
    g = sorted({r["enc"] for r in rows if r["step"] == "step1_coupled"})
    return g


def curves(rows, arm, step, readout, key="val_acc", axis="enc"):
    """{seed: {lambda: value}} for one (arm, step, readout)."""
    out = defaultdict(dict)
    for r in rows:
        if r["arm"] == arm and r["step"] == step and r["readout"] == readout:
            out[r["seed"]][r[axis]] = r[key]
    return {s: v for s, v in out.items()}


def pick(cur, grid):
    seeds = sorted(cur)
    lams = [l for l in grid if all(l in cur[s] for s in seeds)]
    if not lams or not seeds:
        return None
    p, eps, acc, wr, mr = consensus(cur, lams, seeds)
    return {"lam": p, "eps": eps, "accept": acc, "n_seeds": len(seeds),
            "worst_rank": wr, "mean_rank": mr,
            "per_seed_argmax": [max(cur[s], key=cur[s].get) for s in seeds]}


def at(rows, arm, step, readout, enc, ro, key):
    v = [r[key] for r in rows if r["arm"] == arm and r["step"] == step
         and r["readout"] == readout and r["enc"] == enc and r["ro"] == ro]
    return v


def ms(v):
    v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
    return (float(np.mean(v)), float(np.std(v, ddof=0)), len(v)) if v else (float("nan"),) * 3


def fmt_lam(l):
    return "(" + ",".join(f"{c:.2f}" for c in l) + ")"


def exp1(rows, arm, grid, out):
    print(f"\n{'='*100}\nEXPERIMENT 1 -- preference landscape agreement   [arm={arm}]\n{'='*100}")
    ad = curves(rows, arm, "step1_coupled", "dim")
    pa = pick(ad, grid)
    res = {"adaptive": {"pick": list(pa["lam"]), "accept": pa["accept"],
                        "per_seed_argmax": [list(x) for x in pa["per_seed_argmax"]]}}
    seeds = sorted(ad)
    print(f"\n(a) validation-selected preference per read-out   (consensus over {len(seeds)} seeds)")
    print(f"{'read-out':<24} {'consensus lam*':>18} {'accept':>8} {'worstRank':>10} "
          f"{'per-seed argmax == consensus':>30}")
    rowsout = []
    for ro in ["dim"] + FIXED:
        cur = (ad if ro == "dim" else curves(rows, arm, "step2_fixed_readout", ro))
        p = pick(cur, grid)
        if p is None:
            continue
        n_same = sum(1 for x in p["per_seed_argmax"] if x == p["lam"])
        print(f"{RO_NICE[ro]:<24} {fmt_lam(p['lam']):>18} {p['accept']:>5}/{p['n_seeds']} "
              f"{p['worst_rank']:>10} {n_same:>27}/{p['n_seeds']}")
        rowsout.append((ro, p))
        res[ro] = {"pick": list(p["lam"]), "accept": p["accept"],
                   "worst_rank": p["worst_rank"],
                   "per_seed_argmax": [list(x) for x in p["per_seed_argmax"]]}

    print(f"\n(b) landscape agreement with the ADAPTIVE landscape, per seed then "
          f"mean+-sd  (n={len(grid)} preferences)")
    print(f"{'read-out':<24} {'Pearson r':>20} {'Spearman rho':>20} "
          f"{'range (pp)':>14} {'|lam*-lam*_ad|_1':>18}")
    ad_rng = ms([max(ad[s].values()) - min(ad[s].values()) for s in seeds])
    print(f"{RO_NICE['dim']:<24} {'(reference)':>20} {'(reference)':>20} "
          f"{ad_rng[0]:>9.2f}+-{ad_rng[1]:.2f} {0.0:>18.2f}")
    for ro, p in rowsout:
        if ro == "dim":
            continue
        cur = curves(rows, arm, "step2_fixed_readout", ro)
        pr_, sp_, rg_ = [], [], []
        for s in seeds:
            x = [ad[s][l] for l in grid]
            y = [cur[s][l] for l in grid]
            pr_.append(pearson(x, y)); sp_.append(spearman(x, y))
            rg_.append(max(y) - min(y))
        a, b, _ = ms(pr_); c, d, _ = ms(sp_); e, f, _ = ms(rg_)
        dist = sum(abs(u - v) for u, v in zip(p["lam"], pa["lam"]))
        npos = sum(1 for z in pr_ if z > 0)
        print(f"{RO_NICE[ro]:<24} {a:>+9.3f}+-{b:.3f}[{npos}/{len(pr_)}] "
              f"{c:>+10.3f}+-{d:.3f} {e:>9.2f}+-{f:.2f} {dist:>18.2f}")
        res[ro].update({"pearson_vs_adaptive": [a, b], "spearman_vs_adaptive": [c, d],
                        "range_pp": [e, f], "l1_dist_to_adaptive_pick": dist,
                        "n_seeds_pearson_positive": npos})

    print(f"\n(c) TEST performance at the preference the ADAPTIVE read-out selected "
          f"({fmt_lam(pa['lam'])}),\n    against each read-out's own "
          f"validation-selected preference. Acc2 non-neutral / zero-included.")
    print(f"{'read-out':<24} {'at adaptive lam*':>26} {'at own lam*':>26} {'dim':>5}")
    for ro in ["dim"] + FIXED:
        step = "step1_coupled" if ro == "dim" else "step2_fixed_readout"
        p = res[ro]["pick"]
        own = tuple(p)

        def _get(lam):
            # step2 rows are indexed by the ENCODER preference (the read-out is
            # fixed); step1 rows have enc == ro, so one lookup serves both.
            v_nn, v_zi, dd = [], [], []
            for r in rows:
                if (r["arm"] == arm and r["step"] == step and r["readout"] == ro
                        and r["enc"] == tuple(round(c, 6) for c in lam)):
                    v_nn.append(r["test_nn"]); v_zi.append(r["test_acc"]); dd.append(r["dim"])
            return ms(v_nn), ms(v_zi), (dd[0] if dd else 0)
        (a1, s1, _), (z1, zs1, _), d1 = _get(pa["lam"])
        (a2, s2, _), (z2, zs2, _), d2 = _get(own)
        print(f"{RO_NICE[ro]:<24} {a1:>8.2f}+-{s1:4.2f} / {z1:5.2f} "
              f"{a2:>13.2f}+-{s2:4.2f} / {z2:5.2f} {d1:>5}")
        res[ro]["test_at_adaptive_pick_nn"] = [a1, s1]
        res[ro]["test_at_own_pick_nn"] = [a2, s2]
    json.dump(res, open(os.path.join(out, f"exp1_{arm}.json"), "w"), indent=1)
    return res


def exp2(rows, arm, grid, out):
    print(f"\n{'='*100}\nEXPERIMENT 2 -- encoder preference x read-out preference "
          f"(15 x 15)   [arm={arm}]\n{'='*100}")
    M = defaultdict(dict)
    for r in rows:
        if r["arm"] == arm and r["readout"] == "dim" and r["step"] in (
                "step1_coupled", "step4_matrix"):
            M[r["seed"]].setdefault(r["enc"], {})[r["ro"]] = r["val_acc"]
    seeds = sorted(M)
    full = [s for s in seeds if all(len(M[s].get(e, {})) == len(grid) for e in grid)]
    if not full:
        print("  no complete 15x15 matrix in the CSV (run with --matrix); skipping")
        return None
    A = np.array([[[M[s][e][r] for r in grid] for e in grid] for s in full])  # seed,enc,ro
    mean = A.mean(0)
    print(f"\n  seed-mean validation accuracy, rows = ENCODER preference, "
          f"cols = READ-OUT preference  (n={len(full)} seeds)")
    hdr = "        " + " ".join(f"{fmt_lam(r)[1:-1].replace('0.00','0').replace('1.00','1'):>12}"
                                for r in grid[:5]) + "  ..."
    print(hdr)
    for i, e in enumerate(grid):
        print(f"  {fmt_lam(e):<16}" + " ".join(f"{mean[i, j]:>12.2f}" for j in range(5))
              + f"   row mean {mean[i].mean():.2f}")
    # how much of the variation is encoder vs read-out
    gm = mean.mean()
    ss_enc = len(grid) * ((mean.mean(1) - gm) ** 2).sum()
    ss_ro = len(grid) * ((mean.mean(0) - gm) ** 2).sum()
    ss_tot = ((mean - gm) ** 2).sum()
    print(f"\n  variance decomposition of the seed-mean matrix:")
    print(f"    ENCODER main effect   {100*ss_enc/ss_tot:6.2f} %   "
          f"(row-mean range {mean.mean(1).max()-mean.mean(1).min():.2f} pp)")
    print(f"    READ-OUT main effect  {100*ss_ro/ss_tot:6.2f} %   "
          f"(col-mean range {mean.mean(0).max()-mean.mean(0).min():.2f} pp)")
    print(f"    interaction+residual  {100*(ss_tot-ss_enc-ss_ro)/ss_tot:6.2f} %")
    # is one encoder preference consistently best, whatever the read-out?
    print(f"\n  consistency of the ENCODER ranking across the 15 read-out columns"
          f"  (per seed, then pooled)")
    wins = defaultdict(int)
    for j in range(len(grid)):
        wins[grid[int(np.argmax(mean[:, j]))]] += 1
    print("    columns won by each encoder preference (seed-mean): " + ", ".join(
        f"{fmt_lam(k)}={v}" for k, v in sorted(wins.items(), key=lambda kv: -kv[1])[:5]))
    cc = []
    for j in range(len(grid)):
        for k in range(j + 1, len(grid)):
            cc.append(spearman(mean[:, j], mean[:, k]))
    print(f"    mean Spearman between encoder-rankings of two different read-out "
          f"columns: {np.nanmean(cc):+.3f} (sd {np.nanstd(cc):.3f}, "
          f"{len(cc)} pairs)")
    # the diagonal vs the best off-diagonal readout for each encoder
    diag = np.array([mean[i, i] for i in range(len(grid))])
    best_ro = mean.max(1)
    print(f"\n  coupled diagonal mean {diag.mean():.2f} pp vs best read-out per "
          f"encoder {best_ro.mean():.2f} pp  (diag is optimal for "
          f"{int((diag >= mean.max(1) - 1e-9).sum())}/{len(grid)} encoder points)")
    np.save(os.path.join(out, f"exp2_matrix_{arm}.npy"), A)
    json.dump({"grid": [list(g) for g in grid], "seeds": full,
               "ss_pct": {"encoder": 100*ss_enc/ss_tot, "readout": 100*ss_ro/ss_tot,
                          "interaction": 100*(ss_tot-ss_enc-ss_ro)/ss_tot},
               "col_spearman_mean": float(np.nanmean(cc)),
               "col_spearman_sd": float(np.nanstd(cc)),
               "diag_mean": float(diag.mean()), "best_ro_mean": float(best_ro.mean())},
              open(os.path.join(out, f"exp2_{arm}.json"), "w"), indent=1)
    return mean


def exp3(rows, grid, out):
    print(f"\n{'='*100}\nEXPERIMENT 3 -- matched controls  (preference fixed on "
          f"VALIDATION, then read on test)\n{'='*100}")
    arms = sorted({r["arm"] for r in rows})
    res = {}

    def report(label, arm, step, readout, axis, note=""):
        cur = curves(rows, arm, step, readout, axis=axis)
        if not cur:
            return None
        p = pick(cur, grid)
        if p is None:
            return None
        nn, zi = [], []
        for s in sorted(cur):
            sel = [r for r in rows if r["arm"] == arm and r["step"] == step
                   and r["readout"] == readout and r["seed"] == s and r[axis] == p["lam"]]
            if sel:
                nn.append(sel[0]["test_nn"]); zi.append(sel[0]["test_acc"])
        a, b, n = ms(nn); c, d, _ = ms(zi)
        print(f"  {label:<52} {fmt_lam(p['lam'])}  "
              f"Acc2nn {a:6.2f}+-{b:4.2f}  acc {c:6.2f}+-{d:4.2f}  (n={n}) {note}")
        res[label] = {"arm": arm, "step": step, "readout": readout,
                      "val_pick": list(p["lam"]), "test_nn": [a, b],
                      "test_acc": [c, d], "n_seeds": n}
        return nn

    print("\n(1) preference-INDEPENDENT encoder + ADAPTIVE read-out")
    for arm in ("neither", "loss_only"):
        if arm in arms:
            report(f"    {arm} (blind encoder) + dim@64", arm, "step1_coupled",
                   "dim", "ro")
    print("\n(2) FIXED centroid STEER encoder + ADAPTIVE read-out")
    for arm in ("paper", "full", "lora_only"):
        if arm in arms:
            report(f"    {arm} @ centroid encoder + dim@64", arm,
                   "step3_encoder_pinned", "dim", "ro")
    print("\n(3) preference-CONDITIONED STEER encoder + FIXED read-out")
    for arm in ("paper", "full", "lora_only"):
        if arm in arms:
            for ro in ("none", "dim_uniform"):
                report(f"    {arm} conditioned encoder + {RO_NICE[ro]}", arm,
                       "step2_fixed_readout", ro, "enc")
    print("\n(4) FULL STEER (the reported setup: encoder and read-out coupled)")
    for arm in ("paper", "full", "lora_only"):
        if arm in arms:
            report(f"    {arm} coupled + dim@64", arm, "step1_coupled", "dim", "enc")

    base = res.get("    paper coupled + dim@64")
    if base:
        print(f"\n  paired deltas against '{'paper coupled + dim@64'.strip()}' "
              f"(Acc2 non-neutral, pp)")
        for k, v in res.items():
            if v is base or v["n_seeds"] != base["n_seeds"]:
                continue
            print(f"    {k:<52} {v['test_nn'][0] - base['test_nn'][0]:+7.2f}")
    json.dump(res, open(os.path.join(out, "exp3_controls.json"), "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261119_mosei_readout")
    ap.add_argument("--arm", default="paper", help="arm for experiments 1 and 2")
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.dir, "cells_*.csv")))
    if not paths:
        sys.exit(f"no cells_*.csv under {a.dir}")
    rows = load(paths)
    grid = grid_of(rows)
    print(f"loaded {len(rows)} cells from {len(paths)} shard(s); "
          f"{len(grid)} preferences; arms={sorted({r['arm'] for r in rows})}; "
          f"seeds={sorted({r['seed'] for r in rows})}")
    for f in sorted(glob.glob(os.path.join(a.dir, "meta_*.json"))):
        m = json.load(open(f))
        for r in m["runs"]:
            print(f"   {r['arm']:<10} s{r['seed']}  enc_cond={r['enc_conditioned']} "
                  f"scale={r['enc_adapter_scale']} alpha_meta={r['lora_alpha_meta']} "
                  f"h-lam-invariance={r['h_lambda_invariance_max_abs']:.3e}")
        for k, v in (m.get("validation_vs_stored") or {}).items():
            print(f"   reproduction {k}: {v['status']} "
                  f"max|diff|={v.get('max_abs_diff_pp')} pp")
    if a.arm in {r["arm"] for r in rows}:
        exp1(rows, a.arm, grid, a.dir)
        exp2(rows, a.arm, grid, a.dir)
    exp3(rows, grid, a.dir)


if __name__ == "__main__":
    main()
