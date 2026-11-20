#!/usr/bin/env python3
"""Analysis for head_fixed_readout_probe.py.

The question, at the level the SSL objective actually operates on:

    lam_R  up  =>  Shape       prediction up ?
    lam_U1 up  =>  Deformation prediction up ?
    lam_U2 up  =>  Texture     prediction up ?

with the readout held identical across preferences, so the preference can only
act through W(lambda) inside the encoder.

Spearman is computed across the 15 preferences WITHIN a seed, then summarised
over seeds as mean +- sd with the count of seeds in the claimed (positive)
direction. With 15 points |rho| >= 0.521 is p < 0.05 two-sided. Accuracy
saturates on Trifeature, so the MI lower bound H(Y) - CE_test (bits) is the
primary field and accuracy is reported alongside; a bound from one linear
decoder is not mutual information and not a PID quantity.

The preference reported per task is the one with the best VALIDATION accuracy,
never the best test accuracy.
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
TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
CONFIGS = ["concat768", "equal255", "equal96"]
VERTEX = {"share": (1.0, 0.0, 0.0), "unique1": (0.0, 1.0, 0.0),
          "unique2": (0.0, 0.0, 1.0)}
SIG = 0.521


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")

    def rank(v):
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[o] = np.arange(len(v), dtype=float)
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


def summ(vals, sig=SIG):
    v = [x for x in vals if not math.isnan(x)]
    if not v:
        return {"mean": float("nan"), "sd": float("nan"), "n_pos": 0,
                "n_sig_pos": 0, "n": 0}
    a = np.array(v)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=0)),
            "n_pos": int((a > 0).sum()),
            "n_sig_pos": int((a > sig).sum()), "n": len(v)}


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("lam_R", "lam_U1", "lam_U2", "test_acc", "val_acc",
                  "test_ce_bits", "H_bits", "mi_lb_bits", "best_C"):
            r[k] = float(r[k])
        r["seed"] = int(r["seed"])
    return rows


def build(rows, field):
    """(arm, cfg, seed) -> {task -> {lam -> value}} and the ordered lam list."""
    t = defaultdict(lambda: defaultdict(dict))
    lams = []
    for r in rows:
        lam = (round(r["lam_R"], 6), round(r["lam_U1"], 6), round(r["lam_U2"], 6))
        if lam not in lams:
            lams.append(lam)
        t[(r["arm"], r["config"], r["seed"])][r["task"]][lam] = r[field]
    lams.sort(key=lambda p: (-p[0], -p[1]))
    return t, lams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_head_fixed")
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "fixed_readout_measures.csv"))
    out = {"sig_threshold": SIG, "configs": CONFIGS}

    for field, tag in (("mi_lb_bits", "mi"), ("test_acc", "acc")):
        tb, lams = build(rows, field)
        seeds = sorted({s for (_, _, s) in tb})
        o = {"lambdas": [list(l) for l in lams], "seeds": seeds,
             "corr": {}, "level": {}, "range": {}, "vertices": {}}
        for cfg in CONFIGS:
            for arm in ARMS:
                key = f"{arm}|{cfg}"
                ss = [s for s in seeds if (arm, cfg, s) in tb]
                if not ss:
                    continue
                # 3x3: coordinate c vs task t
                M = np.stack([[[spearman([l[c] for l in lams],
                                         [tb[(arm, cfg, s)][t][l] for l in lams])
                                for t in TASKS] for c in (0, 1, 2)] for s in ss])
                o["corr"][key] = {
                    "mean": np.nanmean(M, 0).tolist(),
                    "sd": np.nanstd(M, 0, ddof=0).tolist(),
                    "diag": [summ(M[:, i, i]) for i in range(3)],
                    "n_seeds": len(ss)}
                o["level"][key] = {t: [float(np.mean([[tb[(arm, cfg, s)][t][l]
                                                       for l in lams] for s in ss])),
                                       float(np.std([np.mean([tb[(arm, cfg, s)][t][l]
                                                              for l in lams])
                                                     for s in ss], ddof=0))]
                                   for t in TASKS}
                o["range"][key] = {t: [float(np.mean([max(tb[(arm, cfg, s)][t].values())
                                                      - min(tb[(arm, cfg, s)][t].values())
                                                      for s in ss])),
                                       float(np.std([max(tb[(arm, cfg, s)][t].values())
                                                     - min(tb[(arm, cfg, s)][t].values())
                                                     for s in ss], ddof=0))]
                                   for t in TASKS}
                o["vertices"][key] = {
                    vn: {t: [float(np.mean([tb[(arm, cfg, s)][t][v] for s in ss])),
                             float(np.std([tb[(arm, cfg, s)][t][v] for s in ss], ddof=0))]
                         for t in TASKS}
                    for vn, v in VERTEX.items()}
        out[tag] = o

    # ---- preference selected on VALIDATION, scored on test -------------------
    vtb, lams = build(rows, "val_acc")
    ttb, _ = build(rows, "test_acc")
    mtb, _ = build(rows, "mi_lb_bits")
    sel = {}
    for cfg in CONFIGS:
        for arm in ARMS:
            ss = [s for s in sorted({s for (_, _, s) in vtb})
                  if (arm, cfg, s) in vtb]
            if not ss:
                continue
            d = {}
            for t in TASKS:
                picks, accs, mis, nties = [], [], [], []
                for s in ss:
                    vv = {l: vtb[(arm, cfg, s)][t][l] for l in lams}
                    top = max(vv.values())
                    # how many preferences are tied at the top: when validation
                    # accuracy is saturated EVERY preference ties and argmax just
                    # returns the first in list order, which is the share vertex.
                    # Without this count a tie reads as a correct selection.
                    nties.append(sum(1 for l in lams if vv[l] >= top - 1e-12))
                    best = max(lams, key=lambda l: vv[l])
                    picks.append(list(best))
                    accs.append(ttb[(arm, cfg, s)][t][best])
                    mis.append(mtb[(arm, cfg, s)][t][best])
                d[t] = {"picked_lambdas": picks,
                        "n_tied_at_top": nties,
                        "mean_n_tied": float(np.mean(nties)),
                        "test_acc_at_pick": [float(np.mean(accs)),
                                             float(np.std(accs, ddof=0))],
                        "mi_lb_at_pick": [float(np.mean(mis)),
                                          float(np.std(mis, ddof=0))],
                        "n_at_claimed_vertex": int(sum(
                            1 for p in picks if tuple(p) == VERTEX[t]))}
            sel[f"{arm}|{cfg}"] = d
    out["val_selected_preference"] = sel

    # ---- measured lambda-invariance of the blocks ---------------------------
    inv = {}
    for arm in ARMS:
        for s in (42, 43, 44, 45, 46):
            p = os.path.join(a.dir, f"{arm}_s{s}.json")
            if os.path.exists(p):
                j = json.load(open(p))
                inv.setdefault(arm, []).append(j["block_lambda_invariance"])
    out["block_invariance"] = {
        k: {m: float(np.mean([d[m] for d in v])) for m in v[0]}
        for k, v in inv.items()}

    with open(os.path.join(a.dir, "stats_fixed_readout.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ------------------------------ console ----------------------------------
    print("\n===== BLOCK lambda-invariance (max |block(lam_i) - block(lam_0)|) =====")
    for arm, d in out["block_invariance"].items():
        print(f"  {arm:<11} R {d['R_max_abs_dev']:.3e}  U1 {d['U1_max_abs_dev']:.3e}"
              f"  U2 {d['U2_max_abs_dev']:.3e}")

    for tag, title, fmt in (("mi", "MI LOWER BOUND (bits)", "{:.4f}"),
                            ("acc", "TEST TOP-1", "{:.4f}")):
        o = out[tag]
        print(f"\n{'='*94}\n{title}\n{'='*94}")
        for cfg in CONFIGS:
            print(f"\n--- {cfg} ---")
            print("Diagonal Spearman (coordinate c vs its task), mean+-sd over "
                  "seeds  [n positive / n > 0.521]")
            print(f"{'arm':<11}{'lam_R->Shape':>23}{'lam_U1->Deformation':>25}"
                  f"{'lam_U2->Texture':>23}")
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k not in o["corr"]:
                    continue
                d = o["corr"][k]["diag"]
                c = [f"{d[i]['mean']:+.3f}+-{d[i]['sd']:.3f} "
                     f"[{d[i]['n_pos']}/{d[i]['n_sig_pos']}]" for i in range(3)]
                print(f"{arm:<11}{c[0]:>23}{c[1]:>25}{c[2]:>23}")
            print(f"\n{'arm':<11}{'level Shape':>21}{'level Deform':>21}"
                  f"{'level Texture':>21}   (mean over 15 prefs)")
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k not in o["level"]:
                    continue
                L = o["level"][k]
                print(f"{arm:<11}" + "".join(
                    f"{L[t][0]:>14.4f}+-{L[t][1]:.4f}" for t in TASKS))
            print(f"\n{'arm':<11}{'range Shape':>21}{'range Deform':>21}"
                  f"{'range Texture':>21}   (max-min across prefs)")
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k not in o["range"]:
                    continue
                R = o["range"][k]
                print(f"{arm:<11}" + "".join(
                    f"{R[t][0]:>14.4f}+-{R[t][1]:.4f}" for t in TASKS))

    print(f"\n{'='*94}\nPREFERENCE SELECTED ON VALIDATION, scored on test\n{'='*94}")
    for cfg in CONFIGS:
        print(f"\n--- {cfg} ---")
        print(f"{'arm':<11}{'task':<13}{'test acc':>18}{'MI LB':>18}"
              f"{'= claimed vertex':>19}{'mean #tied/15':>15}")
        for arm in ARMS:
            k = f"{arm}|{cfg}"
            if k not in out["val_selected_preference"]:
                continue
            for t in TASKS:
                d = out["val_selected_preference"][k][t]
                print(f"{arm:<11}{TNICE[t]:<13}"
                      f"{d['test_acc_at_pick'][0]:>11.4f}+-{d['test_acc_at_pick'][1]:.4f}"
                      f"{d['mi_lb_at_pick'][0]:>11.4f}+-{d['mi_lb_at_pick'][1]:.4f}"
                      f"{d['n_at_claimed_vertex']:>17}/5"
                      f"{d['mean_n_tied']:>15.1f}")

    print(f"\nwrote {a.dir}/stats_fixed_readout.json")


if __name__ == "__main__":
    main()
