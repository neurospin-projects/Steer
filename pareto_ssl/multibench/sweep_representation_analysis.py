#!/usr/bin/env python
"""What does each loss-weighted baseline actually encode?

Control for the reviewer question "why not train N baselines with different loss
weights and pick per task, instead of one PRISM?". For each method (GMC / CoMM /
FactorCL) we have 15 separately trained models on a weight grid. Two analyses:

A. REPRESENTATION SPREAD -- 15x15 linear CKA on the test split. If the 15 models are
   near-identical (CKA ~ 1) then the sweep is one representation trained 15 times, and
   picking among them cannot offer a per-task family.

B. PER-TASK INFORMATION PROFILE -- probe every model on the five MOSEI multitask labels
   and ask, per task, which weighting wins (selected on CV inside valid, never test).
   PRISM's headline claim is that different tasks pick different preferences. The
   baseline analogue is the same question: do sentiment / happy / sad / anger / disgust
   land on DIFFERENT weightings, or all on the same one?

Balanced accuracy throughout: the emotion labels are imbalanced (disgust ~83% negative)
so plain accuracy rewards a constant predictor.

Representations come from `probe.py --save_z`, i.e. the exact z behind the reported
numbers, not a re-implementation of feature extraction.

Usage
  python pareto_ssl/multibench/sweep_representation_analysis.py --z_dir <dir> --out sweep_analysis.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

LABEL_NAMES = ["sentiment", "happy", "sad", "anger", "surprise", "disgust", "fear"]
TASKS = ["sentiment", "happy", "sad", "anger", "disgust"]
CS = (0.01, 0.1, 1.0, 10.0)


def linear_cka(X, Y):
    """Identical to probe.linear_cka."""
    X = X - X.mean(0); Y = Y - Y.mean(0)
    xy = np.linalg.norm(X.T @ Y, "fro") ** 2
    xx = np.linalg.norm(X.T @ X, "fro") ** 2
    yy = np.linalg.norm(Y.T @ Y, "fro") ** 2
    return float(xy / np.sqrt(xx * yy))


def weights_of(path):
    m = re.search(r"_lw([0-9-]+)_", os.path.basename(path) + "_")
    return m.group(1) if m else "?"


def _decode(tag):
    """'05-025-025' -> (0.5, 0.25, 0.25); '0071-0929' -> (0.071, 0.929)."""
    return tuple(float(t[0] + "." + t[1:]) if len(t) > 1 else float(t) for t in tag.split("-"))


def probe_task(zv, yv, zt, yt):
    """C by stratified CV inside valid; refit on all valid; balanced acc on test."""
    if len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
        return None, None, None
    k = int(min(5, np.bincount(yv).min()))
    if k < 2:
        return None, None, None
    sc = StandardScaler().fit(zv)
    zv_s, zt_s = sc.transform(zv), sc.transform(zt)
    best_c, best_cv, best_se = CS[0], -np.inf, 0.0
    for c in CS:
        s = []
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(zv_s, yv):
            clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(zv_s[tr], yv[tr])
            s.append(balanced_accuracy_score(yv[te], clf.predict(zv_s[te])))
        if np.mean(s) > best_cv:
            best_c, best_cv = c, float(np.mean(s))
            best_se = float(np.std(s, ddof=1) / np.sqrt(len(s)))
    clf = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced").fit(zv_s, yv)
    return 100 * best_cv, 100 * balanced_accuracy_score(yt, clf.predict(zt_s)), 100 * best_se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z_dir", required=True)
    ap.add_argument("--methods", default="gmc,comm,factorcl")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--out", default="sweep_analysis.json")
    a = ap.parse_args()

    report = {}
    for m in a.methods.split(","):
        files = sorted(glob.glob(os.path.join(a.z_dir, f"{m}_filmnone*lw*_seed{a.seed}.npz")))
        if not files:
            print(f"[{m}] no npz found, skipping"); continue
        files.sort(key=lambda f: _decode(weights_of(f)))
        W = [weights_of(f) for f in files]
        Z = [np.load(f) for f in files]
        n = len(files)
        print(f"\n{'='*78}\n{m.upper()}  -- {n} models\n{'='*78}")

        # ---- A. representation spread ------------------------------------------------
        C = np.ones((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                C[i, j] = C[j, i] = linear_cka(Z[i]["z_test"], Z[j]["z_test"])
        off = C[~np.eye(n, dtype=bool)]
        adj = [C[i, i + 1] for i in range(n - 1)]
        print(f"A. CKA spread (test)   mean off-diag {off.mean():.3f}   min {off.min():.3f}   "
              f"adjacent-grid mean {np.mean(adj):.3f}")
        i_lo, j_lo = np.unravel_index(np.argmin(C + np.eye(n)), C.shape)
        print(f"   most different pair: {W[i_lo]} vs {W[j_lo]}  CKA {C[i_lo, j_lo]:.3f}")

        # ---- B. per-task information profile -----------------------------------------
        if "y7_valid" not in Z[0].files:
            print("B. skipped: npz has no y7 labels (probe was not run on mosei_multitask)")
            report[m] = dict(weights=W, cka=C.tolist()); continue
        prof = {}
        print(f"\nB. balanced accuracy on TEST, weighting selected per task by CV inside VALID")
        print(f"   {'weights':12s} " + " ".join(f"{t:>10s}" for t in TASKS))
        for wi, z in zip(W, Z):
            row = {}
            for t in TASKS:
                k = LABEL_NAMES.index(t)
                yv = (z["y7_valid"][:, k] > 0).astype(int)
                yt = (z["y7_test"][:, k] > 0).astype(int)
                row[t] = probe_task(z["z_valid"], yv, z["z_test"], yt)
            prof[wi] = row
            print(f"   {wi:12s} " + " ".join(
                f"{row[t][1]:10.2f}" if row[t][1] is not None else f"{'--':>10s}" for t in TASKS))

        # A raw argmax per task is NOT evidence of a per-task preference: over 15
        # near-equivalent models it picks arbitrary weightings, and on a synthetic sweep
        # of 15 IDENTICAL models it still reported 5 "distinct winners". So use the same
        # epsilon-acceptance rule as PRISM's consensus: a weighting is ACCEPTABLE for a
        # task if its validation score is within eps of the best, eps = median CV standard
        # error across the 15 models. The real question is then whether ONE weighting is
        # acceptable for every task -- if so the sweep offers no per-task family.
        winners, accept = {}, {}
        for t in TASKS:
            cands = [(w, prof[w][t]) for w in W if prof[w][t][0] is not None]
            wv, (cv, te, _) = max(cands, key=lambda x: x[1][0])
            eps = float(np.median([c[1][2] for c in cands]))
            acc = [w for w, r in cands if r[0] >= cv - eps]
            accept[t] = acc
            winners[t] = dict(weights=wv, val_cv=cv, test=te, eps=eps, n_acceptable=len(acc),
                              oracle_test=max(c[1][1] for c in cands),
                              spread=max(c[1][1] for c in cands) - min(c[1][1] for c in cands))
        print(f"\n   per-task selection (valid CV; acceptable = within eps of best):")
        for t, r in winners.items():
            print(f"     {t:10s} best {r['weights']:12s} test {r['test']:6.2f} | eps {r['eps']:4.2f} "
                  f"-> {r['n_acceptable']:2d}/{n} acceptable | test spread {r['spread']:5.2f}")
        common = sorted(set.intersection(*[set(v) for v in accept.values()]))
        print(f"\n   weightings acceptable for ALL 5 tasks: {len(common)}  {common[:6]}"
              + (" ..." if len(common) > 6 else ""))
        print("   VERDICT: " + ("one weighting serves every task -> the sweep offers NO per-task "
                               "family" if common else
                               "no single weighting serves every task -> tasks genuinely prefer "
                               "different weightings"))
        report[m] = dict(weights=W, cka=C.tolist(), profile={w: {t: list(v) for t, v in r.items()}
                         for w, r in prof.items()}, winners=winners, acceptable=accept, common_acceptable=common)

    json.dump(report, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
