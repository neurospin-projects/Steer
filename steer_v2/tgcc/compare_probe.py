"""Test 7 / cross-cluster equivalence: compare a probe.py validation output produced on TGCC with the stored Jean-Zay one
for the same checkpoint and protocol (curve over the 15 preferences, selected lambda, test accuracy).
    python compare_probe.py <new probe_validation.json> <stored probe_validation.json>
"""
import json
import sys

import numpy as np

n, s = (json.load(open(p)) for p in sys.argv[1:3])
lam_n, lam_s = [tuple(x) for x in n["lambdas"]], [tuple(x) for x in s["lambdas"]]
assert lam_n == lam_s, "different preference grids"
dv = np.abs(np.array(n["val_acc_pct"]) - np.array(s["val_acc_pct"]))
out = dict(max_val_diff_pp=float(dv.max()), mean_val_diff_pp=float(dv.mean()), n_identical=int((dv < 0.005).sum()), n=len(dv),
           best_lambda=(n["best_lambda"], s["best_lambda"]), test=(n["test_top1_acc"], s["test_top1_acc"]),
           test_diff_pp=round(n["test_top1_acc"] - s["test_top1_acc"], 3))
print(json.dumps(out, indent=1))
print("EVAL EQUIVALENT" if dv.max() <= 0.5 and abs(out["test_diff_pp"]) <= 0.5 else "EVAL DIFFERS (inspect: hardware numerics or a pipeline change)")
