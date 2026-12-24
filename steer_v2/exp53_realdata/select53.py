"""Exp53: selection of the shared reference by the rule of EXP53_PROTOCOL.md (validation only), then the shortcut diagnostics of the chosen checkpoints on validation and test.   python3 select53.py --dataset humor"""
import argparse
import glob
import json
import os

import numpy as np
import torch

import data53 as D
import enc53 as N
from obj53 import C
from retrieval53 import Retrieval
from train53 import OUT, erank, features

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); dev = "cuda"; data = D.Real(a.dataset, dev); res = dict(rule={}, diagnostics={}); torch.manual_seed(0)
key = "equal_other_video" if a.dataset != "humor" else "equal"; T = {s: Retrieval(data.len[s][data.usable[s]], data.group[s][data.usable[s]]) for s in ("valid", "test")}; m = N.make(data, 42, dev, True); N.mode(m, False)


def mean(r, q, f): return float(np.mean([r[d][q][f] for d in r]))


def r2(Z, s="valid"):
    """length predicted from a frozen representation: ridge (linear) and a small network, trained on training samples"""
    from sklearn.neural_network import MLPRegressor
    A, B = Z["train"].double().cpu().numpy(), Z[s].double().cpu().numpy(); mu, sd = A.mean(0), A.std(0) + 1e-9; A, B = (A - mu) / sd, (B - mu) / sd; y, v = data.len["train"].astype(float), data.len[s].astype(float); c, e = y.mean(), y.std(); y, v = (y - c) / e, (v - c) / e
    w = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ y); q = MLPRegressor(hidden_layer_sizes=(128,), early_stopping=True, max_iter=60, random_state=0).fit(A, y).predict(B); f = lambda p: float(1 - ((v - p) ** 2).sum() / ((v - v.mean()) ** 2).sum()); return dict(linear=f(B @ w), mlp=f(q))      # noqa: E731


def diagnose(name, clean, aug):
    """clean, aug: {split: {r1, r2}}"""
    res["diagnostics"][name] = {f"{s}_{t}": T[s](q[s]["r1"][data.usable[s]], q[s]["r2"][data.usable[s]]) for t, q in (("clean", clean), ("augmented", aug)) if q for s in T}


best = {}
for run in ("shared_standard", "shared_controlled"):
    R = []
    for p in sorted(glob.glob(os.path.join(OUT, "exp53", "runs", a.dataset, f"{run}_s42", "snapshots", "ep*"))):
        N.load(m, p); Z = features(m, data, "valid", C); u = data.usable["valid"]; r = T["valid"](Z["r1"][u], Z["r2"][u]); R.append(dict(epoch=int(p[-3:]), path=p, mrr=mean(r, "equal", "mrr"), r=r))
        print(f"{run} epoch {R[-1]['epoch']:3d}: equal-length MRR {R[-1]['mrr']:.4f} (chance {r['vision_to_text']['equal']['chance_mrr']:.4f}); top-1 " + " | ".join(f"{d} {q} {100 * r[d][q]['top1']:.1f} ({100 * r[d][q]['top1_ci'][0]:.1f}, {100 * r[d][q]['top1_ci'][1]:.1f})" for d in r for q in dict.fromkeys(("random", key))) + f" | loss {mean(r, key, 'loss'):.3f} (ln 32 = 3.466)", flush=True)
    if R:
        b = max(R, key=lambda q: q["mrr"]); ok = {d: dict(top1=b["r"][d][key]["top1"] >= 1.5 / 32, ci=b["r"][d][key]["top1_ci"][0] > 1 / 32, loss=b["r"][d][key]["loss"] < np.log(32)) for d in b["r"]}; b["pass"] = all(all(v.values()) for v in ok.values()); best[run] = b; res["rule"][run] = dict(epoch=b["epoch"], mrr=b["mrr"], conditions={d: {k: bool(x) for k, x in v.items()} for d, v in ok.items()}, passed=bool(b["pass"]), all_epochs=[dict(epoch=q["epoch"], mrr=q["mrr"]) for q in R]); print("  ->", run, "epoch", b["epoch"], "PASS" if b["pass"] else "FAIL", ok)
P = {k: v for k, v in best.items() if v["pass"]}; pick = None
if P:
    pick = max(P, key=lambda k: P[k]["mrr"]); pick = "shared_controlled" if len(P) == 2 and abs(P["shared_standard"]["mrr"] - P["shared_controlled"]["mrr"]) < .005 else pick; res["reference"] = dict(run=pick, epoch=P[pick]["epoch"], folder=os.path.relpath(P[pick]["path"], OUT))
print("REFERENCE", a.dataset, res.get("reference", "none: Stage B is held")); res["length_r2"] = {}
for name, p in [("untrained", None)] + [(k, v["path"]) for k, v in best.items()]:
    m = N.make(data, 42, dev, True); N.mode(m, False); p and N.load(m, p); Z = {s: features(m, data, s, C) for s in ("train", "valid", "test")}; W = {s: features(m, data, s, C, seed=99) for s in T}; diagnose(name, Z, W); res["length_r2"][name] = {k: r2({s: Z[s][k] for s in Z}) for k in ("h1", "h2", "r1", "r2")}; res.setdefault("rank", {})[name] = {k: erank(Z["valid"][k]) for k in ("h1", "h2", "r1", "r2")}
L = {s: torch.nn.functional.one_hot(torch.as_tensor(data.len[s], device=dev), 60).double() for s in T}; res["diagnostics"]["length only"] = {f"{s}_clean": T[s](L[s][data.usable[s]], L[s][data.usable[s]]) for s in T}
o = os.path.join(OUT, "exp53", "analysis"); os.makedirs(o, exist_ok=True); json.dump(res, open(os.path.join(o, f"select_{a.dataset}.json"), "w"), indent=1)
for n, r in res["diagnostics"].items():
    for s in ("test_clean", "test_augmented"):
        if s in r:
            print(f"{n:18s} {s:15s}", " | ".join(f"{d}: true {q['losses']['true']:.2f}, random {q['losses']['random']:.2f}, same length {q['losses']['same']:.2f}, share {'unstable' if q['length_share'] is None else format(q['length_share'], '.2f')}, top-1 of 32 random {100 * q['random']['top1']:.1f}, equal length {100 * q['equal']['top1']:.1f}" + (f", other video {100 * q['equal_other_video']['top1']:.1f}, same video (8) {100 * q['video']['top1']:.1f}" if "video" in q else "") for d, q in r[s].items()))
print("length R2 linear/MLP:", {n: {k: f"{v['linear']:.2f}/{v['mlp']:.2f}" for k, v in q.items()} for n, q in res["length_r2"].items()})
