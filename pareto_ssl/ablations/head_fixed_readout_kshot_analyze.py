#!/usr/bin/env python3
"""Analysis for head_fixed_readout_kshot_probe.py (the paper's k-shot regime).

Same three questions as the full-supervision version, asked under the label
budget the reported Trifeature numbers were produced under:

    lam_R  up  =>  Shape       up ?
    lam_U1 up  =>  Deformation up ?
    lam_U2 up  =>  Texture     up ?

readout held identical across preferences, so the preference acts only through
W(lambda) inside the encoder.

Aggregation. Each (arm, seed) was probed on `--draws` independent k-shot
subsamples, the same exemplars at all 15 preferences. Accuracy is averaged over
draws FIRST, then Spearman is taken across the 15 preferences within a seed,
then summarised over the 5 seeds. Averaging first is what makes the preference
comparison stable at 1 shot; the per-draw correlation is also reported, as the
honest picture of what a single draw -- which is what the paper's protocol uses
-- actually supports. With 15 points |rho| >= 0.521 is p<0.05 two-sided.

The `paper_rng42` draw (benchmark.py's single fixed subsample) is excluded from
every average and reported separately.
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
PAPER = "paper_rng42"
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


def summ(v, sig=SIG):
    v = [x for x in v if not math.isnan(x)]
    if not v:
        return {"mean": float("nan"), "sd": float("nan"), "n_pos": 0,
                "n_sig_pos": 0, "n": 0}
    a = np.array(v)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=0)),
            "n_pos": int((a > 0).sum()), "n_sig_pos": int((a > sig).sum()),
            "n": len(v)}


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("lam_R", "lam_U1", "lam_U2", "test_acc", "val_acc",
                  "test_ce_bits", "H_bits", "mi_lb_bits", "best_C"):
            r[k] = float(r[k])
        r["seed"] = int(r["seed"]); r["shots"] = int(r["shots"])
    return rows


def build(rows, field, paper=False):
    """(arm, cfg, seed) -> {task -> {lam -> [per-draw values]}}."""
    t = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    lams = []
    for r in rows:
        is_paper = r["draw"] == PAPER
        if is_paper != paper:
            continue
        lam = (round(r["lam_R"], 6), round(r["lam_U1"], 6), round(r["lam_U2"], 6))
        if lam not in lams:
            lams.append(lam)
        t[(r["arm"], r["config"], r["seed"])][r["task"]][lam].append(r[field])
    lams.sort(key=lambda p: (-p[0], -p[1]))
    return t, lams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_head_fixed_1shot")
    a = ap.parse_args()
    rows = load(os.path.join(a.dir, "kshot_measures.csv"))
    shots = rows[0]["shots"]
    n_draws = len({r["draw"] for r in rows if r["draw"] != PAPER})
    out = {"shots": shots, "n_draws": n_draws, "sig_threshold": SIG,
           "configs": CONFIGS}

    for field, tag in (("test_acc", "acc"), ("mi_lb_bits", "mi")):
        tb, lams = build(rows, field)
        seeds = sorted({s for (_, _, s) in tb})
        o = {"lambdas": [list(l) for l in lams], "seeds": seeds,
             "corr": {}, "corr_per_draw": {}, "level": {}, "range": {},
             "vertices": {}}
        for cfg in CONFIGS:
            for arm in ARMS:
                key = f"{arm}|{cfg}"
                ss = [s for s in seeds if (arm, cfg, s) in tb]
                if not ss:
                    continue
                # draw-averaged curves, one per (seed, task)
                cur = {s: {t: np.array([np.mean(tb[(arm, cfg, s)][t][l])
                                        for l in lams]) for t in TASKS}
                       for s in ss}
                M = np.stack([[[spearman([l[c] for l in lams], cur[s][t])
                                for t in TASKS] for c in (0, 1, 2)] for s in ss])
                o["corr"][key] = {"mean": np.nanmean(M, 0).tolist(),
                                  "sd": np.nanstd(M, 0, ddof=0).tolist(),
                                  "diag": [summ(M[:, i, i]) for i in range(3)],
                                  "n_seeds": len(ss)}
                # per-draw: what a SINGLE k-shot draw supports
                pd_ = {}
                for ti, t in enumerate(TASKS):
                    rr = []
                    for s in ss:
                        raw = np.array([tb[(arm, cfg, s)][t][l] for l in lams])
                        for d in range(raw.shape[1]):
                            rr.append(spearman([l[ti] for l in lams], raw[:, d]))
                    pd_[t] = summ(rr)
                o["corr_per_draw"][key] = pd_
                o["level"][key] = {t: [float(np.mean([cur[s][t] for s in ss])),
                                       float(np.std([cur[s][t].mean() for s in ss],
                                                    ddof=0))] for t in TASKS}
                o["range"][key] = {t: [float(np.mean([cur[s][t].max() - cur[s][t].min()
                                                      for s in ss])),
                                       float(np.std([cur[s][t].max() - cur[s][t].min()
                                                     for s in ss], ddof=0))]
                                   for t in TASKS}
                o["vertices"][key] = {
                    vn: {t: [float(np.mean([cur[s][t][lams.index(v)] for s in ss])),
                             float(np.std([cur[s][t][lams.index(v)] for s in ss],
                                          ddof=0))] for t in TASKS}
                    for vn, v in VERTEX.items()}
        out[tag] = o

    # ---- preference selected on VALIDATION, scored on test ------------------
    vtb, lams = build(rows, "val_acc")
    ttb, _ = build(rows, "test_acc")
    sel = {}
    for cfg in CONFIGS:
        for arm in ARMS:
            ss = [s for s in sorted({s for (_, _, s) in vtb}) if (arm, cfg, s) in vtb]
            if not ss:
                continue
            d = {}
            for t in TASKS:
                picks, accs, nt = [], [], []
                for s in ss:
                    vv = {l: np.mean(vtb[(arm, cfg, s)][t][l]) for l in lams}
                    top = max(vv.values())
                    nt.append(sum(1 for l in lams if vv[l] >= top - 1e-12))
                    b = max(lams, key=lambda l: vv[l])
                    picks.append(list(b))
                    accs.append(np.mean(ttb[(arm, cfg, s)][t][b]))
                # the paper's convention, for contrast: per-seed MAX over lambda
                # of the TEST score, which is a 15-way selection made on test
                bestt = [max(np.mean(ttb[(arm, cfg, s)][t][l]) for l in lams)
                         for s in ss]
                d[t] = {"picked_lambdas": picks, "mean_n_tied": float(np.mean(nt)),
                        "test_acc_at_val_pick": [float(np.mean(accs)),
                                                 float(np.std(accs, ddof=0))],
                        "n_at_claimed_vertex": int(sum(1 for p in picks
                                                       if tuple(p) == VERTEX[t])),
                        "best_over_lambda_on_test": [float(np.mean(bestt)),
                                                     float(np.std(bestt, ddof=1))]}
            sel[f"{arm}|{cfg}"] = d
    out["val_selected_preference"] = sel

    # ---- the paper's single fixed draw, reported separately -----------------
    ptb, _ = build(rows, "test_acc", paper=True)
    if ptb:
        pap = {}
        for cfg in CONFIGS:
            for arm in ARMS:
                ss = [s for s in sorted({s for (_, _, s) in ptb})
                      if (arm, cfg, s) in ptb]
                if not ss:
                    continue
                d = {}
                for ti, t in enumerate(TASKS):
                    cur = {s: np.array([ptb[(arm, cfg, s)][t][l][0] for l in lams])
                           for s in ss}
                    rr = [spearman([l[ti] for l in lams], cur[s]) for s in ss]
                    v = [cur[s][lams.index(VERTEX[t])] for s in ss]
                    bo = [cur[s].max() for s in ss]
                    d[t] = {"rho": summ(rr),
                            "at_vertex": [float(np.mean(v)), float(np.std(v, ddof=1))],
                            "best_over_lambda": [float(np.mean(bo)),
                                                 float(np.std(bo, ddof=1))]}
                pap[f"{arm}|{cfg}"] = d
        out["paper_single_draw"] = pap

    with open(os.path.join(a.dir, "stats_kshot.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ------------------------------ console ----------------------------------
    print(f"\n{shots}-shot, {n_draws} independent draws + the paper's fixed draw")
    for tag, title in (("acc", "TEST TOP-1"), ("mi", "MI LOWER BOUND (bits)")):
        o = out[tag]
        print(f"\n{'='*96}\n{title}\n{'='*96}")
        for cfg in CONFIGS:
            print(f"\n--- {cfg} ---")
            print("Diagonal Spearman, draw-averaged curves  [n seeds positive / "
                  "n > 0.521]")
            print(f"{'arm':<11}{'lam_R->Shape':>23}{'lam_U1->Deformation':>25}"
                  f"{'lam_U2->Texture':>23}")
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k not in o["corr"]:
                    continue
                d = o["corr"][k]["diag"]
                print(f"{arm:<11}" + "".join(
                    f"{f'{d[i]['mean']:+.3f}+-{d[i]['sd']:.3f} [{d[i]['n_pos']}/{d[i]['n_sig_pos']}]':>{w}}"
                    for i, w in enumerate((23, 25, 23))))
            print("per SINGLE draw (5 seeds x draws)  [n positive / n > 0.521]")
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k not in o["corr_per_draw"]:
                    continue
                d = o["corr_per_draw"][k]
                print(f"{arm:<11}" + "".join(
                    f"{f'{d[t]['mean']:+.3f}+-{d[t]['sd']:.3f} [{d[t]['n_pos']}/{d[t]['n']}]':>{w}}"
                    for t, w in zip(TASKS, (23, 25, 23))))
            print(f"\n{'arm':<11}{'level Shape':>21}{'level Deform':>21}"
                  f"{'level Texture':>21}")
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k in o["level"]:
                    L = o["level"][k]
                    print(f"{arm:<11}" + "".join(
                        f"{L[t][0]:>14.4f}+-{L[t][1]:.4f}" for t in TASKS))
            print(f"{'arm':<11}{'range Shape':>21}{'range Deform':>21}"
                  f"{'range Texture':>21}")
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k in o["range"]:
                    R = o["range"][k]
                    print(f"{arm:<11}" + "".join(
                        f"{R[t][0]:>14.4f}+-{R[t][1]:.4f}" for t in TASKS))

    print(f"\n{'='*96}\nVERTEX TABLE (test top-1, draw-averaged)\n{'='*96}")
    for cfg in CONFIGS:
        print(f"\n--- {cfg} ---   rows = preference vertex")
        for arm in ARMS:
            k = f"{arm}|{cfg}"
            if k not in out["acc"]["vertices"]:
                continue
            print(f"  {NICE[arm]}")
            for vn in TASKS:
                c = out["acc"]["vertices"][k][vn]
                print(f"    @lam_{ {'share':'R','unique1':'U1','unique2':'U2'}[vn] }=1 "
                      + "  ".join(f"{TNICE[t]} {c[t][0]*100:6.2f}+-{c[t][1]*100:.2f}"
                                  for t in TASKS))

    print(f"\n{'='*96}\nPREFERENCE SELECTED ON VALIDATION vs the paper's "
          f"best-over-lambda\n{'='*96}")
    for cfg in CONFIGS:
        print(f"\n--- {cfg} ---")
        print(f"{'arm':<11}{'task':<13}{'test@val-pick':>18}{'= vertex':>10}"
              f"{'#tied':>7}{'best-over-lam (test)':>22}")
        for arm in ARMS:
            k = f"{arm}|{cfg}"
            if k not in out["val_selected_preference"]:
                continue
            for t in TASKS:
                d = out["val_selected_preference"][k][t]
                print(f"{arm:<11}{TNICE[t]:<13}"
                      f"{d['test_acc_at_val_pick'][0]*100:>11.2f}"
                      f"+-{d['test_acc_at_val_pick'][1]*100:.2f}"
                      f"{d['n_at_claimed_vertex']:>8}/5{d['mean_n_tied']:>7.1f}"
                      f"{d['best_over_lambda_on_test'][0]*100:>15.2f}"
                      f"+-{d['best_over_lambda_on_test'][1]*100:.2f}")

    if "paper_single_draw" in out:
        print(f"\n{'='*96}\nTHE PAPER'S SINGLE FIXED DRAW (rng 42), test top-1 %"
              f"\n{'='*96}")
        print(f"{'cfg':<11}{'arm':<11}{'task':<13}{'rho':>22}{'at vertex':>16}"
              f"{'best-over-lam':>16}")
        for cfg in CONFIGS:
            for arm in ARMS:
                k = f"{arm}|{cfg}"
                if k not in out["paper_single_draw"]:
                    continue
                for t in TASKS:
                    d = out["paper_single_draw"][k][t]
                    print(f"{cfg:<11}{arm:<11}{TNICE[t]:<13}"
                          f"{d['rho']['mean']:>+9.3f}+-{d['rho']['sd']:.3f}"
                          f" [{d['rho']['n_pos']}/{d['rho']['n_sig_pos']}]"
                          f"{d['at_vertex'][0]*100:>10.2f}+-{d['at_vertex'][1]*100:.2f}"
                          f"{d['best_over_lambda'][0]*100:>10.2f}"
                          f"+-{d['best_over_lambda'][1]*100:.2f}")

    print(f"\nwrote {a.dir}/stats_kshot.json")


if __name__ == "__main__":
    main()
