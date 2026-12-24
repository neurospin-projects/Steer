"""Checks of the training code: (1) the one-pass losses, routed gradients and variance shares equal those of the validated Exp48/50/54 functions; (2) P and A1 start from the same tensors; (3) which parameters each objective moves; (4) the probe equals scikit-learn.   python3 check53.py --dataset humor"""
import argparse
import sys

import numpy as np
import torch

import data53 as D
import enc53 as N
import obj53 as O
import probe53 as PR

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="humor"); a = ap.parse_args(); dev = "cuda"; bad = []; data = D.Real(a.dataset, dev); m = N.make(data, 42, dev, False); p = N.make(data, 42, dev, True); N.mode(m, False); S, Q, E = O.S, O.Q, O.E


def check(n, ok, info=""):
    print("OK   " if ok else "WRONG", n, info, flush=True); bad.extend([] if ok else [n])


check("P and A1 start from the same tensors", all(torch.equal(u, v) for k in m for u, v in zip(m[k].state_dict().values(), p[k].state_dict().values())))
with torch.no_grad():
    [q.normal_(0, .03) for v in m.values() for n, q in v.named_parameters() if n.split(".")[-1].startswith("A_")]
x = data.pair("train", D.batches(data, "controlled", 42, 0)[0], 3); im = torch.arange(128, device=dev).repeat(2)
with torch.no_grad():
    R = {k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)) for k in (1, 2)}
ctx = dict(im=im, kernel="combo", w={k: .3 + .7 * E.kernel(R[3 - k], .4) for k in (1, 2)}, nb={k: Q.neighbours(R[3 - k], im) for k in (1, 2)}, med=dict(h1=.6, h2=.7)); prefs = [tuple(v) for v in S.X.schedule_prefs("palora", S.GRID, 700, 1000)]; G = O.groups(m, True); gam = {1: .8, 2: 1.3}


def old_terms(m_, x1, x2, lam, c, need):
    n = 128; X = {1: x1, 2: x2}; H = {k: N.encode(m, k, X[k], lam) for k in (1, 2) if lam[0] > 0 or lam[k] > 0}; q = {}
    if lam[0] > 0:
        q["R"] = E.infonce_cross(m["proj_r1"](H[1][:n]), m["proj_r2"](H[2][:n]))
    for k in (1, 2):
        if lam[k] > 0:
            z = m[f"proj_u{k}"](H[k]); q[f"U{k}"] = E.cond_simclr(z[:n], z[n:], c["w"][k])
    return q, {}, H


def grads(f):
    [setattr(q, "grad", None) for v in m.values() for q in v.parameters()]; t = f(); return t, {f"{k}.{n}": q.grad.clone() if q.grad is not None else torch.zeros_like(q) for k, v in m.items() for n, q in v.named_parameters()}


for nm, g in (("A1", {}), ("54E", gam)):
    t1, g1 = grads(lambda: O.step(m, G, prefs, x, ctx, g)); S.terms = old_terms; t2, g2 = grads(lambda: S.accumulate(m, S.T.exclusive_groups(m), prefs, x[1], x[2], ctx, {}, g, False)); S.terms = O.one; e = max(float((g1[k] - g2[k]).norm() / (g2[k].norm() + 1e-12)) for k in g1); check(f"{nm}: losses and routed gradients = Exp54 code, 15 preferences", e < 2e-3 and all(abs(t1[k] - t2[k]) < 1e-4 * (1 + abs(t2[k])) for k in t1), f"largest relative gradient difference {e:.1e}; {({k: round(v, 4) for k, v in t1.items()})}")
tot = {o: grads(lambda: O.step(m, G, [v], x, ctx, {}))[1] for o, v in (("R", (1., 0, 0)), ("U1", (0, 1., 0)), ("U2", (0, 0, 1.)))}; mv = {o: sorted({("M" + k[5] + ("_R" if "_r" in k.rsplit(".", 1)[1] else "_U" if "_u" in k.rsplit(".", 1)[1] else "_base")) if k.startswith("enc") else k.split(".")[0][5:] for k, v in q.items() if float(v.norm()) > 0}) for o, q in tot.items()}
check("exclusive routing", mv == dict(R=["M1_R", "M1_base", "M2_R", "M2_base", "r1", "r2"], U1=["M1_U", "M1_base", "u1"], U2=["M2_U", "M2_base", "u2"]), str(mv)); r = S.residual(m, x[1], x[2], ctx); check("the penalty cancels at the centroid", all(v < 1e-3 for k, v in r.items() if "residual" in k), f"{max(v for k, v in r.items() if 'residual' in k):.1e}")
from sklearn.linear_model import LogisticRegression                  # noqa: E402
g = np.random.default_rng(0); i = np.sort(g.choice(len(data.len["train"]), 1500, replace=False)); Z = torch.cat([(data.X["train", k][i] * data.valid["train"][i][..., None]).sum(1) for k in (1, 2)], 1).double()[:, ::4]; y = torch.as_tensor(data.y["train"][i].T, device=dev); t = PR.standard(Z); w, b = PR.logistic(t(Z), y); d = []
for c, C_ in enumerate(PR.CS):
    q = LogisticRegression(C=C_, class_weight="balanced", max_iter=20000, tol=1e-8).fit(t(Z).cpu().numpy(), y[-1].cpu().numpy()); d.append(float(np.abs(q.predict_proba(t(Z).cpu().numpy())[:, 1] - torch.sigmoid(t(Z) @ w[-1, c] + b[-1, c]).cpu().numpy()).max()))
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score      # noqa: E402
s = t(Z) @ w[-1, 0] + b[-1, 0]; M = PR.metrics(y[-1], s); s, v = s.cpu().numpy(), y[-1].cpu().numpy(); e = max(abs(float(M["bal"]) - balanced_accuracy_score(v, s > 0)), abs(float(M["f1"]) - f1_score(v, s > 0, average="macro")), abs(float(M["auc"]) - roc_auc_score(v, s)))
check("probe = scikit-learn (largest probability difference per C)", max(d) < 2e-2, " ".join(f"{q:.1e}" for q in d)); check("balanced accuracy, macro-F1, AUROC = scikit-learn", e < 1e-9, f"{e:.1e}")
print("CHECK53", a.dataset, "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
