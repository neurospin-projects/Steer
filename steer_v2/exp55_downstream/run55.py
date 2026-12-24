"""Exp55 runner. Stages: first (100 %, two concatenations, vertices + centroid, linear) | full (100 %, all 12 representations, all preferences, linear) | cat (100 %, concatenations only, all preferences) | labels (1, 5, 10, 25 %, 5 subset seeds, two concatenations, all preferences) | cvlow, cv25, cv100 (5 and 10 %, 25 %, 100 %: selection by cross-validation inside the labelled subset) | cvrep, cvrepmore (strict budget for single encoders and heads) | norm (the two other normalisations, vertices + centroid) | mlp
    python3 steer_v2/exp55_downstream/run55.py --root <out> --stage first --models P A1 C1 54E 54B"""
import argparse
import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import core55 as K                                                # noqa: E402

FR = (.01, .05, .10, .25)


def jobs(stage, au, tasks):
    P = list(au["preferences"]); V = [p for p in P if p in ("C", "R", "U1", "U2")]; B = set(au["blocks"]); cat = [r for r in ("enc", "heads", "cat") if set(K.REPS[r]) <= B]; every = [r for r, b in K.REPS.items() if set(b) <= B]
    if stage == "first":
        return [dict(pref=p, rep=r, task=t) for p in V for r in cat for t in tasks]
    if stage == "full":
        return [dict(pref=p, rep=r, task=t) for p in P for r in every for t in tasks]
    if stage == "cat":
        return [dict(pref=p, rep=r, task=t) for p in P for r in cat for t in tasks]
    if stage == "labels":
        return [dict(pref=p, rep=r, task=t, frac=f, sub=s) for f in FR for s in range(5) for p in P for r in cat for t in tasks]
    if stage == "labrep":                                         # control: every single representation at small budgets (centroid and vertices)
        return [dict(pref=p, rep=r, task=t, frac=f, sub=s) for f in FR for s in range(5) for p in V for r in every if r not in ("enc", "heads", "cat") for t in tasks]
    if stage in ("cvlow", "cv25", "cv100"):                                   # strict budget: C and preference chosen inside the labelled subset, no validation labels
        return [dict(pref=p, rep=r, task=t, frac=f, sub=s, cv=True) for f in {"cvlow": FR[1:3], "cv25": FR[3:], "cv100": (1.,)}[stage] for s in (range(5) if f < 1 else (0,)) for p in P for r in cat for t in tasks]
    if stage in ("cvrep", "cvrepmore"):                           # strict budget for each single encoder or head. cvrep: 5 and 10 %, all preferences; cvrepmore: 25 and 100 %, centroid and vertices
        return [dict(pref=p, rep=r, task=t, frac=f, sub=s, cv=True) for f in (FR[1:3] if stage == "cvrep" else (.25, 1.)) for s in (range(5) if f < 1 else (0,)) for p in (P if stage == "cvrep" else V) for r in ("h1", "h2", "r1", "r2", "u1", "u2") if r in every for t in tasks]
    if stage == "norm":
        return [dict(pref=p, rep=r, task=t, norm=n) for n in ("native", "unit_raw") for p in V for r in cat for t in tasks]
    if stage == "mlp":
        return [dict(pref=p, rep=r, task=t, probe="mlp") for p in V for r in dict.fromkeys(cat + [x for x in ("h1", "h2", "u1", "u2", "r1", "r2") if x in every]) for t in tasks]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--n-jobs", type=int, default=40); a = ap.parse_args(); tasks = json.load(open(os.path.join(a.root, "tasks.json"))); os.makedirs(os.path.join(a.root, "cells"), exist_ok=True)
    with Parallel(n_jobs=a.n_jobs, backend="loky", batch_size="auto") as pool:
        for m in a.models:
            fp = os.path.join(a.root, "cells", f"{a.stage}_{m}.npz"); t0 = time.time()
            if os.path.exists(fp):
                continue
            au = json.load(open(os.path.join(a.root, "features", m, "audit.json"))); J = jobs(a.stage, au, tasks); J.sort(key=lambda j: -j.get("frac", 1.)); R = [r for q in pool(delayed(K.cell)(a.root, m, spec=tasks[j["task"]], **j) for j in J) for r in q]
            np.savez_compressed(fp + ".tmp.npz", rows=json.dumps([r[0] for r in R]), pred=np.stack([r[1] for r in R])); os.replace(fp + ".tmp.npz", fp); print(f"{a.stage} {m}: {len(J)} cells, {len(R)} fits, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
