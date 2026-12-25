"""Exp72 evaluation of one frozen model: digit classification, 10-class softmax regression, top-1 accuracy.
Features: every block L2-normalised, joined, standardised on the labelled rows (as everywhere). Penalty 0.5 |w|^2 + C sum CE, C in {0.01, 0.1, 1, 10}; convex optimum in double precision on the GPU (compared with scikit-learn by --check).
Budgets: 5, 10, 25 % of the training RECORDINGS (5 subsets, all their images), C and preference from 5-fold cross-validation with whole recordings in a fold; 100 %: from the recording-disjoint validation split.
    python3 eval72.py --model P@42      (P A1 54E SimCLR shared CoMM FactorCL; raw@42; untrained@42)      -> icml_outputs/exp72/cells/<model>@<seed>.npz"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import pipe72 as P

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--check", action="store_true"); ap.add_argument("--fast", action="store_true", help="TEST ONLY"); a = ap.parse_args(); out = os.environ.get("SMOKE_OUT") or P.M.BASE; P.install(out); sys.path.append(os.environ.get("COMM_CODE") or os.path.join(P.TR.D.ROOT, "CoMM"))
import probe53 as PR                                                # noqa: E402
import eval58 as E8                                                 # noqa: E402

E8.OUT = out; dev, t0, CS = "cuda", time.time(), PR.CS; fp = os.path.join(out, "cells", a.model + ".npz"); os.makedirs(os.path.dirname(fp), exist_ok=True)
if os.path.exists(fp) and not a.check:
    sys.exit(0)
data = P.TR.D.Real("avmnist", dev); S = P.M.SPLITS; Y = {s: torch.as_tensor(data.label[s], device=dev) for s in S}; g = data.group["train"]; name, sd = a.model.split("@")


def softmax(X, y, M, cs=CS, iters=2500, tol=1e-6):
    """X (K, n, d), rows with M (K, n) = 0 are ignored in problem k; y (n,) -> W (K, C, d + 1, 10): minimum of mean CE + 0.5 |w|^2 / (C n_k), all together. Accelerated descent with the fixed bound 0.5 X'X / n + 1 / (C n) of the Hessian as metric (Boehning), restarted when it moves against the last step"""
    K, _, d = X.shape; n = M.sum(1).view(-1, 1, 1); X1 = torch.cat([X, torch.ones(*X.shape[:2], 1, dtype=X.dtype, device=X.device)], 2); Xm = (X1 * M[..., None]).transpose(1, 2) / n; e, Q = torch.linalg.eigh(Xm @ X1 / 2); X1, Xm, Q, e = X1[:, None], Xm[:, None], Q[:, None], e.clamp(min=0)[:, None, :, None]; r = 1 / (torch.tensor(cs, dtype=X.dtype, device=X.device)[None, :, None, None] * n[:, None]); T = F.one_hot(y, 10).to(X.dtype)[None, None]; reg = torch.ones(d + 1, 1, dtype=X.dtype, device=X.device); reg[-1] = 0; w = v = torch.zeros(K, len(cs), d + 1, 10, dtype=X.dtype, device=X.device); t = torch.ones(K, len(cs), 1, 1, dtype=X.dtype, device=X.device); den = e + r
    for it in range(iters):
        g = Xm @ ((X1 @ v).softmax(-1) - T) + r * reg * v; new = v - Q @ ((Q.transpose(-1, -2) @ g) / den); up = ((v - new) * (new - w)).sum((2, 3), keepdim=True) > 0; s = (1 + torch.sqrt(1 + 4 * t * t)) / 2; v = new + torch.where(up, 0., (t - 1) / s) * (new - w); w = new; t = torch.where(up, 1., s)
        if it % 50 == 49 and float(g.abs().max()) < tol:
            break
    return w


def score(Z, y): return dict(acc=(Z.argmax(-1) == y).double().mean(-1), ce=torch.stack([F.cross_entropy(z, y) for z in Z]))


def fit_eval(A, y, ev, group=None, cv=None):
    """problem 0: all labelled rows; problems 1-5: without fold k"""
    M = torch.ones(1, len(A), dtype=A.dtype, device=A.device)
    if cv is not None:
        f = torch.as_tensor(PR.folds(group, cv), device=A.device); M = torch.cat([M, torch.stack([(f != k).to(A.dtype) for k in range(5)])])
    ts = [PR.standard(A[m > 0]) for m in M]; X = torch.stack([t(A) for t in ts]); W = softmax(X, y, M); f_ = lambda Z, w: Z @ w[:, :-1] + w[:, -1:]; Z = {k: f_(ts[0](v), W[0]) for k, (v, _) in ev.items()}; S_ = {k: score(Z[k], ev[k][1]) for k in ev}      # noqa: E731
    if cv is not None:
        z = torch.zeros(len(CS), len(A), 10, dtype=A.dtype, device=A.device)
        for k in range(5):
            z[:, f == k] = f_(X[k + 1][f == k], W[k + 1])
        S_["cv"] = score(z, y)
    return S_, Z


with torch.no_grad():
    if name == "raw":
        R, own = {"C": {s: dict(m1=data.X[s, 1].flatten(1), m2=F.avg_pool2d(data.X[s, 2].float() / 255., 4).flatten(1)) for s in S}}, None; [z.update(cat=torch.cat([z["m1"], z["m2"]], 1)) for z in R["C"].values()]
    else:
        R, own = E8.representations(name if name == "untrained" else f"{'exp53' if name == 'shared' else 'exp58'}/{'shared_standard' if name == 'shared' else name}@{sd}", data, dev)
if name == "untrained":
    own = ("h1", "h2")
REPS = E8.REPS | dict(r1u1=("r1", "u1"), r2u2=("r2", "u2"), shared=("r1", "r2"), unique=("u1", "u2")); print(a.model, f"features {time.time() - t0:.0f} s", flush=True)
if a.check:
    from sklearn.linear_model import LogisticRegression
    J = lambda s: PR.join([R["C"][s][b] for b in ("h1", "h2")]); X = J("train"); i = PR.subset(g, .05, 0); t = PR.standard(X[i]); one = lambda A: torch.ones(1, len(A), dtype=A.dtype, device=dev); softmax(X[i][None], Y["train"][i], one(X[i]), iters=5)      # noqa: E731
    for n, k, v in (("5 %, with folds", i, 0), ("all labels", np.arange(len(X)), None)):
        t1 = time.time(); fit_eval(X[k], Y["train"][k], {"test": (J("test"), Y["test"])}, g[k], v)[0]["test"]["acc"].sum().item(); print(f"{n}: {time.time() - t1:.1f} s")
    W = softmax(t(X[i])[None], Y["train"][i], one(X[i]))[0]; Xt = t(J("test"))
    for j, c in enumerate(CS):
        q = LogisticRegression(C=c, max_iter=5000, tol=1e-8).fit(t(X[i]).cpu().numpy(), data.label["train"][i]); p = torch.as_tensor(q.predict_proba(Xt.cpu().numpy()), device=dev); r = (Xt @ W[j, :-1] + W[j, -1:]).softmax(-1); print(f"C {c}: largest probability difference to scikit-learn {float((p - r).abs().max()):.1e}, accuracy {100 * float((r.argmax(1) == Y['test']).double().mean()):.2f}")
    sys.exit()
rows, M, pred = [], {}, []
for p, Z in R.items():
    for rep, bl in REPS.items():
        if not set(bl) <= set(Z["train"]) or (own and not set(bl) <= set(own)) or (len(R) > 1 and p != "C" and rep in ("h1", "h2")):
            continue
        if len(R) > 1 and len(bl) == 1 and p not in ("C", "R", "U1", "U2"):      # single heads: centroid and vertices only
            continue
        X = {s: PR.join([Z[s][b] for b in bl]) if name != "raw" else torch.cat([Z[s][b] for b in bl], 1).double() for s in S}
        for fr in ((.05, .1, .25, 1.) if rep in ("heads", "enc", "cat") else (.05, .1, 1.) if len(bl) > 1 else (1.,)):
            for sub in range((1 if a.fast else 5) if fr < 1 else 1):
                i = PR.subset(g, fr, sub); q, z = fit_eval(X["train"][i], Y["train"][i], {s: (X[s], Y[s]) for s in ("valid", "test")}, g[i], sub if fr < 1 else None); rows.append(dict(pref=p, rep=rep, frac=fr, subset=sub, n=len(i), recordings=len(set(g[i])), dim=X["train"].shape[1])); sel = q["cv" if fr < 1 else "valid"]; j = int((sel["acc"].round(decimals=6) - 1e-6 * sel["ce"]).argmax()); rows[-1] |= dict(C=CS[j], selection=100 * float(sel["acc"][j]), valid=100 * float(q["valid"]["acc"][j]), test=100 * float(q["test"]["acc"][j])); pred.append(z["test"][j].argmax(-1).cpu().numpy().astype(np.uint8))
    if p == "C":
        print("centroid", {r["rep"]: round(r["test"], 1) for r in rows if r["frac"] == 1}, f"{time.time() - t0:.0f} s", flush=True)
np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), pred=np.stack(pred), y=data.label["test"], group=data.group["test"]); os.replace(fp + ".tmp.npz", fp); print("DONE", a.model, len(rows), f"cells {time.time() - t0:.0f} s", flush=True)
