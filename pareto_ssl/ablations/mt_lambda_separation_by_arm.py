"""Per-task lambda separation PER ARM -- does the headline claim need the encoder?

The paper's headline is "one model, only the lambda READ-OUT differs per task, and
different tasks want different lambda", validated at ratio 4.76 / R2 0.488 /
blocked-permutation p 0.0002 (task_lambda_probe_moseimt_ap5_decompR_lc025_m5.json).
Every one of those runs is a preference-CONDITIONED encoder, so the claim has never
been tested on a lambda-blind arm. This script extracts the same statistic per arm
from the local readout-budget study, which probed all four arms x 5 seeds.

The statistic is COPIED VERBATIM from task_lambda_probe.py (_ss / _stats /
_blocked_perm_p) so the numbers are commensurable, not re-derived.

  point  = that (task, seed)'s argmax preference on VALIDATION, as a 3-vector
  group  = task          -- do different tasks want different lambda?
  block  = training seed -- tasks inside one run share an encoder, so their
                            lambda* are correlated and the shuffle must respect it

TWO LIMITS, both load-bearing -- read before quoting any number:
  1. The readout-budget study is the `base` family (prefs_per_batch = 0, all 15),
     NOT the reported `_m5`. Its enc_dir confirms `..._ablloss_only_base_seed42`.
  2. Its protocol is fit-on-train-16265 / select-on-valid-1869 / test-4643, while
     the reported statistic uses probe_fit=cv_valid with 5 folds. So absolute
     ratios are NOT comparable to 4.76; only the four arms are comparable to each
     other.
Also n = 25 (5 tasks x 5 seeds) and the points are argmaxes, so this is noisy.

RESULT (2026-11-10): the arm ordering FLIPS with readout and metric -- `full` spans
0.79 to 8.49 and `neither` 0.95 to 4.26 across the 6 (readout, metric) cells, and 9
of 24 arm-cells are non-significant. Restricted to the paper's own readout
(dim@64) both metrics agree that the CONDITIONED arm is n.s. (p = 0.28 auc, 0.12
bacc) while the fully blind arm is significant (0.0006 / 0.027) -- but the
instability elsewhere means this cannot settle the question. The clean test is
task_lambda_probe.py at the reported config on the `_m5` full vs loss_only arms.

Usage:
    python3 pareto_ssl/ablations/mt_lambda_separation_by_arm.py \
        reprobe_20261108_mosei_readout_budget dim@64 auc
"""

import json, glob, os, random, sys
from collections import defaultdict
import numpy as np

def _ss(points, groups):
    X = np.asarray(points, dtype=float); g = np.asarray(groups)
    grand = X.mean(0); ss_tot = float(((X - grand) ** 2).sum()); ss_w = 0.0
    for t in np.unique(g):
        sub = X[g == t]; ss_w += float(((sub - sub.mean(0)) ** 2).sum())
    return ss_tot - ss_w, ss_w, ss_tot

def _stats(points, groups):
    ssb, ssw, sst = _ss(points, groups)
    k = len(np.unique(groups)); n = len(points)
    r2 = ssb / sst if sst > 0 else float("nan")
    ratio = ((ssb / (k - 1)) / (ssw / (n - k)) if k > 1 and n > k and ssw > 0 else float("inf"))
    return dict(r2=r2, ratio=ratio, ss_between=ssb, ss_within=ssw, ss_total=sst)

def _blocked_perm_p(points, groups, blocks, obs_r2, n_perm=20000, seed=0):
    rng = random.Random(seed); groups = list(groups); blocks = list(blocks)
    idx_by_block = defaultdict(list)
    for i, b in enumerate(blocks): idx_by_block[b].append(i)
    hits = 0; perm = list(groups)
    for _ in range(n_perm):
        for _b, idxs in idx_by_block.items():
            lab = [groups[i] for i in idxs]; rng.shuffle(lab)
            for i, l in zip(idxs, lab): perm[i] = l
        if _stats(points, perm)["r2"] >= obs_r2 - 1e-12: hits += 1
    return (hits + 1) / (n_perm + 1)

ROOT = sys.argv[1] if len(sys.argv) > 1 else "reprobe_20261108_mosei_readout_budget"
RO = sys.argv[2] if len(sys.argv) > 2 else "dim@64"
MET = sys.argv[3] if len(sys.argv) > 3 else "auc"

for arm in ("full", "lora_only", "loss_only", "neither"):
    pts, grp, blk, picks = [], [], [], defaultdict(list)
    cond = set()
    for f in sorted(glob.glob(f"{ROOT}/{arm}_s4?.json")):
        d = json.load(open(f)); s = d["seed"]; prefs = d["preferences"]
        cond.add(d["enc_cond"])
        for task in d["tasks"]:
            cur = [e[MET] for e in d["acc"][task][RO]["val"]]
            i = int(np.argmax(cur))
            pts.append(prefs[i]); grp.append(task); blk.append(s)
            picks[task].append(tuple(prefs[i]))
    if not pts: print(f"{arm}: no files"); continue
    st = _stats(pts, grp)
    p = _blocked_perm_p(pts, grp, blk, st["r2"], n_perm=20000)
    print(f"{arm:10s} enc_cond={str(sorted(cond)):8s} n={len(pts):3d}  "
          f"ratio={st['ratio']:5.2f}  R2={st['r2']:.3f}  p={p:.4f}")
    for task in picks:
        uniq = sorted(set(picks[task]))
        print(f"     {task:10s} lambda* over 5 seeds: {len(uniq)} distinct  {uniq}")
