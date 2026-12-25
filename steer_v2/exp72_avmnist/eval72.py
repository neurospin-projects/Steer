"""Exp72 evaluation of one frozen model: digit classification, 10-class softmax regression, top-1 accuracy.
Features: every block L2-normalised, joined, standardised on the labelled rows (as everywhere). Penalty 0.5 |w|^2 + C sum CE, C in {0.01, 0.1, 1, 10}; optimum by L-BFGS in double precision on the GPU (compared with scikit-learn by --check).
Budgets: 5, 10, 25 % of the training RECORDINGS (5 subsets, all their images), C and preference from 5-fold cross-validation with whole recordings in a fold; 100 %: from the recording-disjoint validation split.
    python3 eval72.py --model P@42      (P A1 54E SimCLR shared CoMM FactorCL; raw@42; untrained@42)      -> icml_outputs/exp72/cells/<model>@<seed>.npz"""
import argparse
import json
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


def softmax(X, y, cs=CS, iters=400):
    """X (n, d) standardised, y (n,) -> W (C, d + 1, 10). All C in one L-BFGS problem per C, warm start from the smaller C"""
    X1 = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype, device=X.device)], 1); w, o = torch.zeros(X1.shape[1], 10, dtype=X.dtype, device=X.device), []
    for c in cs:
        w = w.detach().clone().requires_grad_(True); q = torch.optim.LBFGS([w], max_iter=iters, max_eval=2 * iters, history_size=20, tolerance_grad=1e-7, tolerance_change=1e-11, line_search_fn="strong_wolfe")

        def f(): q.zero_grad(); l_ = F.cross_entropy(X1 @ w, y) + .5 * (w[:-1] ** 2).sum() / (c * len(y)); l_.backward(); return l_
        q.step(f); o.append(w.detach())
    return torch.stack(o)


def score(Z, y): return dict(acc=(Z.argmax(-1) == y).double().mean(-1), ce=torch.stack([F.cross_entropy(z, y) for z in Z]))


def fit_eval(A, y, ev, group=None, cv=None):
    t = PR.standard(A); ap1 = lambda X, W: X @ W[:, :-1] + W[:, -1:]; W = softmax(t(A), y); Z = {k: ap1(t(X), W) for k, (X, _) in ev.items()}; M = {k: score(Z[k], ev[k][1]) for k in ev}      # noqa: E731
    if cv is not None:
        f = torch.as_tensor(PR.folds(group, cv), device=A.device); z = torch.zeros(len(CS), len(A), 10, dtype=A.dtype, device=A.device)
        for k in range(5):
            m = f != k; t = PR.standard(A[m]); z[:, ~m] = ap1(t(A[~m]), softmax(t(A[m]), y[m]))
        M["cv"] = score(z, y)
    return M, Z


with torch.no_grad():
    if name == "raw":
        R, own = {"C": {s: dict(m1=data.X[s, 1].flatten(1), m2=F.avg_pool2d(data.X[s, 2].float() / 255., 4).flatten(1)) for s in S}}, None; [z.update(cat=torch.cat([z["m1"], z["m2"]], 1)) for z in R["C"].values()]
    else:
        R, own = E8.representations(a.model if name == "untrained" else f"{'exp53' if name == 'shared' else 'exp58'}/{'shared_standard' if name == 'shared' else name}@{sd}", data, dev)
if name == "untrained":
    own = ("h1", "h2")
REPS = E8.REPS | dict(r1u1=("r1", "u1"), r2u2=("r2", "u2"), shared=("r1", "r2"), unique=("u1", "u2")); print(a.model, f"features {time.time() - t0:.0f} s", flush=True)
if a.check:
    from sklearn.linear_model import LogisticRegression
    X = PR.join([R["C"]["train"][b] for b in ("h1", "h2")]); i = PR.subset(g, .05, 0); t = PR.standard(X[i]); W = softmax(t(X[i]), Y["train"][i]); Xt = t(PR.join([R["C"]["test"][b] for b in ("h1", "h2")]))
    for j, c in enumerate(CS):
        q = LogisticRegression(C=c, max_iter=5000, tol=1e-8).fit(t(X[i]).cpu().numpy(), data.label["train"][i]); p = torch.as_tensor(q.predict_proba(Xt.cpu().numpy()), device=dev); r = (Xt @ W[j, :-1] + W[j, -1:]).softmax(-1); print(f"C {c}: largest probability difference to scikit-learn {float((p - r).abs().max()):.1e}, accuracy {100 * float((r.argmax(1) == Y['test']).double().mean()):.2f}")
    sys.exit()
rows, M, pred = [], {}, []
for p, Z in R.items():
    for rep, bl in REPS.items():
        if not set(bl) <= set(Z["train"]) or (own and not set(bl) <= set(own)) or (len(R) > 1 and p != "C" and rep in ("h1", "h2")):
            continue
        X = {s: PR.join([Z[s][b] for b in bl]) if name != "raw" else torch.cat([Z[s][b] for b in bl], 1).double() for s in S}
        for fr in (.05, .1, .25, 1.):
            for sub in range((1 if a.fast else 5) if fr < 1 else 1):
                if fr == .25 and rep not in ("heads", "enc", "cat"):
                    continue
                i = PR.subset(g, fr, sub); q, z = fit_eval(X["train"][i], Y["train"][i], {s: (X[s], Y[s]) for s in ("valid", "test")}, g[i], sub if fr < 1 else None); rows.append(dict(pref=p, rep=rep, frac=fr, subset=sub, n=len(i), recordings=len(set(g[i])), dim=X["train"].shape[1])); sel = q["cv" if fr < 1 else "valid"]; j = int((sel["acc"].round(decimals=6) - 1e-6 * sel["ce"]).argmax()); rows[-1] |= dict(C=CS[j], selection=100 * float(sel["acc"][j]), valid=100 * float(q["valid"]["acc"][j]), test=100 * float(q["test"]["acc"][j])); pred.append(z["test"][j].argmax(-1).cpu().numpy().astype(np.uint8))
    if p == "C":
        print("centroid", {r["rep"]: round(r["test"], 1) for r in rows if r["frac"] == 1}, f"{time.time() - t0:.0f} s", flush=True)
np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), pred=np.stack(pred), y=data.label["test"], group=data.group["test"]); os.replace(fp + ".tmp.npz", fp); print("DONE", a.model, len(rows), f"cells {time.time() - t0:.0f} s", flush=True)
