#!/usr/bin/env python3
"""Separate the TWO things that differ between our protocol and CoMM's.

Our reported MultiBench numbers and CoMM's published ones differ in several ways
at once. Two of them could each, on their own, explain the whole gap:

    (a) the SPLIT the probe is fitted on   -- valid (1034 rows) vs train (8074);
    (b) the COST GRID it is tuned over     -- 4 values {1e-2..10} vs CLIP's ~96
        values spanning 1e-6 .. 1e6.

`comm_protocol_probe.py` changes both at once (plus the estimator and the
train+valid refit), so it cannot attribute the gap. This script runs the clean
2x2: {fit=valid, fit=train} x {4-value grid, 96-value grid}, holding EVERYTHING
else at our reported protocol -- sklearn LogisticRegression, StandardScaler,
cost chosen on an internal 80/20 split of the fit set, plain top-1 on test.
The fit logic is probe.py:1278-1310 transcribed, not re-invented.

Cell (valid, 4) is the reported protocol, so it doubles as a reproduction check.

Features come from comm_protocol_probe's builders, which reuse probe.py verbatim,
so the representations are the ones behind the reported numbers. Nothing in
probe.py or benchmark_multibench.py is modified or imported differently.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

_PROG = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROG))

from pareto_ssl.multibench import probe as P                       # noqa: E402
from pareto_ssl.multibench.comm_protocol_probe import (            # noqa: E402
    DEV, arm_spec)

# Our reported grid, and CLIP's / CoMM's: 96 log-spaced costs over 1e-6 .. 1e6.
GRID_4 = (1e-2, 0.1, 1.0, 10.0)
GRID_96 = tuple(float(10.0 ** e) for e in np.linspace(-6, 6, 96))


def fit_cell(fit_z, fit_y, te_z, te_y, grid, seed):
    """probe.py's `matched` probe with the cost grid swapped. Returns (acc, C)."""
    sc = P._scaler()
    tr = sc.fit_transform(fit_z)
    te = sc.transform(te_z)
    n = len(tr)
    rng = np.random.default_rng(seed)
    sel_idx = rng.choice(n, size=max(1, n // 5), replace=False)
    sub_idx = np.setdiff1d(np.arange(n), sel_idx)
    skew = P._is_skewed(fit_y)
    cw = "balanced" if skew else None
    score = ((lambda c, X, y: balanced_accuracy_score(y, c.predict(X))) if skew
             else (lambda c, X, y: c.score(X, y)))
    best_C, best_val = grid[0], -1.0
    for C in grid:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=seed,
                                 class_weight=cw).fit(tr[sub_idx], fit_y[sub_idx])
        v = score(clf, tr[sel_idx], fit_y[sel_idx])
        if v > best_val:
            best_val, best_C = v, C
    clf = LogisticRegression(C=best_C, max_iter=1000, random_state=seed,
                             class_weight=cw).fit(tr, fit_y)
    pred = clf.predict(te)
    return {
        "top1": round(100.0 * float((pred == te_y).mean()), 2),
        "macro": round(100.0 * float(balanced_accuracy_score(te_y, pred)), 2),
        "best_C": float(best_C),
        "C_at_edge": bool(best_C in (grid[0], grid[-1])),
        "n_fit": int(n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="humor")
    ap.add_argument("--arms", nargs="+", default=["steer", "comm", "cross_self"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"C-grid x fit-split factorial | {args.dataset} | device={DEV}")
    print(f"grids: 4 -> {GRID_4}   96 -> 1e-6 .. 1e6 ({len(GRID_96)} values)")
    for arm in args.arms:
        for seed in args.seeds:
            tag = f"{arm}_s{seed}"
            dst = os.path.join(args.out, tag + ".json")
            if os.path.exists(dst):
                print(f"  {tag}: exists, skip")
                continue
            enc_dir, builder, kw = arm_spec(arm, args.dataset, seed)
            if not os.path.isdir(enc_dir):
                print(f"  {tag}: MISSING {enc_dir}")
                continue
            print(f"  {tag}: {os.path.basename(enc_dir)}")
            t0 = time.time()
            try:
                feats = builder(str(enc_dir), args.dataset,
                                batch_size=args.batch_size, **kw)
                z = {sp: (np.asarray(v[0], dtype=np.float64),
                          np.asarray(v[1]).reshape(-1)) for sp, v in feats.items()}
                te_z, te_y = z["test"]
                cells = {}
                for split in ("valid", "train"):
                    f_z, f_y = z[split]
                    for gname, grid in (("g4", GRID_4), ("g96", GRID_96)):
                        cells[f"{split}_{gname}"] = fit_cell(
                            f_z, f_y, te_z, te_y, grid, seed)
            except Exception as e:
                print(f"  {tag}: FAILED {type(e).__name__}: {e}")
                continue
            res = dict(arm=arm, seed=seed, dataset=args.dataset,
                       enc_dir=str(enc_dir), lam=kw.get("lam"),
                       dim=int(te_z.shape[1]), seconds=round(time.time() - t0, 1),
                       cells=cells)
            with open(dst, "w") as f:
                json.dump(res, f, indent=1)
            for k, v in cells.items():
                print(f"      {k:10s} top1={v['top1']:5.2f}  C={v['best_C']:.4g}"
                      f"{'  [EDGE]' if v['C_at_edge'] else ''}")
    print("done")


if __name__ == "__main__":
    main()
