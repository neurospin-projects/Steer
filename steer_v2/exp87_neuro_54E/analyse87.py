"""Exp87: comparison of 54E with V1 (5 preferences), as fixed in EXP87_PROTOCOL.md.   python3 analyse87.py --scores scores.csv --name 54E --out summary.json"""
import argparse
import json
import os

import numpy as np
import pandas as pd

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); rank = lambda v: np.argsort(np.argsort(-np.asarray(v)))      # noqa: E731


def consensus_lambda(scores_by_seed, grid):
    """steer_neuro/simplex.py without torch (its import takes minutes here); check_consensus.py compares the two"""
    s = np.array(list(scores_by_seed.values()), dtype=np.float32); acc = (s.max(1, keepdims=True) - s <= float(s.std(0, ddof=1).mean())).sum(0); k = np.array([rank(v) + 1 for v in s]); key = list(zip((-acc).tolist(), k.max(0).tolist(), k.mean(0).tolist())); i = min(range(len(grid)), key=lambda i: key[i]); return grid[i], int(acc[i])


spearmanr = lambda x, y: (np.corrcoef(rank(x), rank(y))[0, 1],)      # noqa: E731

ap = argparse.ArgumentParser(); ap.add_argument("--scores"); ap.add_argument("--name", default="54E"); ap.add_argument("--out"); a = ap.parse_args(); S, T = range(42, 47), ("prematurity", "cognition", "isomap"); R = f"{P}/steer_neuro/results/external_probe_"
d = pd.read_csv(R + "M5_seeds_full.csv"); d["seed"] = d.config.str[-5:].map({"86330": 42, "86331": 43, "86332": 44, "86346": 45, "86347": 46}); d = d[d.seed.notna()]; D = {"V1": d.rename(columns={"metric_mean": "score"})[["seed", "task", "lam", "score"]]}
if a.scores and os.path.exists(a.scores):
    e = pd.read_csv(a.scores); e = e[(e.perm == 0) & e.run.str.startswith(a.name + "_s")]; e["seed"] = e.run.str[-2:].astype(int)
    for r, n in (("v1", a.name), ("heads4", a.name + " four heads")):
        if (e.readout == r).any(): D[n] = e[e.readout == r][["seed", "task", "lam", "score"]]      # noqa: E701
O = {}
for n, q in D.items():
    for t in T:
        x = q[(q.task == t) & (q.lam != "centroid")].pivot(index="seed", columns="lam", values="score"); assert x.shape == (5, 15) and x.notna().all().all(), (n, t, x.shape); G = list(x.columns); X = x.values
        pick = lambda ix: G.index(consensus_lambda({S[i]: X[i].tolist() for i in ix}, G)[0])      # noqa: E731
        c = pick(range(5)); loo = [pick([j for j in range(5) if j != i]) for i in range(5)]; m = X.mean(0); rk = [spearmanr(X[i], X[j])[0] for i in range(5) for j in range(i)]
        O[f"{n}|{t}"] = dict(consensus=G[c], per_seed=X[:, c].tolist(), mean=X[:, c].mean(), sd=X[:, c].std(ddof=1), held_out_seed=[X[i, loo[i]] for i in range(5)], held_out_mean=float(np.mean([X[i, loo[i]] for i in range(5)])), held_out_picks=[G[i] for i in loo], best_mean=m.max(), best_mean_lam=G[int(m.argmax())], grid_mean=m.mean(), span=m.max() - m.min(), span_per_seed=(X.max(1) - X.min(1)).tolist(), rank_correlation=float(np.mean(rk)), vertices={k: float(m[G.index(v)]) for k, v in (("R", "1.00_0.00_0.00"), ("U1", "0.00_1.00_0.00"), ("U2", "0.00_0.00_1.00"))}, curve=dict(zip(G, m.tolist())))
for t in T:
    print("==", t)
    for n in D:
        o = O[f"{n}|{t}"]; print(f"  {n:15s} {o['mean']:.3f} ± {o['sd']:.3f} @ {o['consensus']} | seeds {[round(v, 3) for v in o['per_seed']]} | held-out seed {o['held_out_mean']:.3f} | span {o['span']:.3f} | rank corr {o['rank_correlation']:.2f} | R {o['vertices']['R']:.3f} U1 {o['vertices']['U1']:.3f} U2 {o['vertices']['U2']:.3f}")
    if a.name in D:
        v, w = O[f"{a.name}|{t}"], O[f"V1|{t}"]; q = np.array(v["per_seed"]) - w["per_seed"]; O[f"difference|{t}"] = q.tolist(); print(f"  {a.name} - V1: {q.mean():+.3f} (sd {q.std(ddof=1):.3f}), seeds {[round(float(i), 3) for i in q]}, held-out seed {v['held_out_mean'] - w['held_out_mean']:+.3f}")
if a.out: json.dump(O, open(a.out, "w"), indent=1)      # noqa: E701
