"""Experiment 35 -- shared dependence, critic-reliability and collapse diagnostics (used for MultiBench and Trifeature).

All functions take numpy arrays (rows = the SAME samples in both representations). Decoders are fit on train, their
hyper-parameters chosen on validation, and scored on test; every predictability number has a shuffled-pair control
(train pairs broken by a permutation), which estimates the score expected without any dependence.
"""
import math
import sys
import os

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.environ.get("STEER_V1_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from pareto_ssl.factorcl import CLUBInfoNCECritic           # noqa: E402  (the critic STEER trains)


def _c(X):
    return X - X.mean(0, keepdims=True)


def lin_cka(X, Y):
    X, Y = _c(X), _c(Y)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def _rbf(X):
    sq = (X ** 2).sum(1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    s = np.median(D[D > 0]) if (D > 0).any() else 1.0
    return np.exp(-D / s)


def _hc(K):
    n = len(K); H = np.eye(n) - 1.0 / n
    return H @ K @ H


def rbf_cka(X, Y, n=1000, seed=0):
    idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    Kx, Ky = _hc(_rbf(X[idx])), _hc(_rbf(Y[idx]))
    return float((Kx * Ky).sum() / (np.linalg.norm(Kx) * np.linalg.norm(Ky) + 1e-12))


def hsic_test(X, Y, n=500, perms=200, seed=0):
    """biased RBF HSIC (median bandwidth) with a permutation p-value."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    Kx, Ky = _hc(_rbf(X[idx])), _rbf(Y[idx])
    stat = float((Kx * Ky).sum()) / len(idx) ** 2
    null = []
    for _ in range(perms):
        p = rng.permutation(len(idx))
        null.append(float((Kx * Ky[np.ix_(p, p)]).sum()) / len(idx) ** 2)
    null = np.array(null)
    return dict(hsic=stat, null_mean=float(null.mean()), null_sd=float(null.std()), z=float((stat - null.mean()) / (null.std() + 1e-12)),
                p=float((1 + (null >= stat).sum()) / (perms + 1)))


def _r2(Y, P):
    return float(1 - ((Y - P) ** 2).sum() / (((Y - Y.mean(0)) ** 2).sum() + 1e-12))


def predictability(Xtr, Ytr, Xva, Yva, Xte, Yte, seed=0):
    """predict Y from X: ridge (alpha on validation) and a 1-hidden-layer MLP (early stopping); test R^2 + shuffled controls."""
    sx = StandardScaler().fit(Xtr); a, b, c = sx.transform(Xtr), sx.transform(Xva), sx.transform(Xte)
    perm = np.random.default_rng(seed).permutation(len(Ytr))
    out = {}
    for tag, Yt in (("", Ytr), ("_shuffled", Ytr[perm])):
        best = max(((al, _r2(Yva, Ridge(alpha=al).fit(a, Yt).predict(b))) for al in (0.1, 1.0, 10.0, 100.0)), key=lambda t: t[1])
        out["ridge_r2" + tag] = _r2(Yte, Ridge(alpha=best[0]).fit(a, Yt).predict(c))
        mlp = MLPRegressor(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.15, max_iter=300, random_state=seed).fit(a, Yt)
        out["mlp_r2" + tag] = _r2(Yte, mlp.predict(c))
    return out


def collapse(Z, labels=None, n=2000, seed=0):
    idx = np.random.default_rng(seed).choice(len(Z), min(n, len(Z)), replace=False); Z = Z[idx]
    s = np.linalg.svd(_c(Z), compute_uv=False); p = s / (s.sum() + 1e-12)
    C = np.cov(Z.T); off = C - np.diag(np.diag(C))
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12); S = Zn @ Zn.T
    out = dict(erank=float(np.exp(-(p * np.log(p + 1e-12)).sum())), spectrum=(s[:16] / (s[0] + 1e-12)).round(4).tolist(),
               var_mean=float(Z.var(0).mean()), var_min=float(Z.var(0).min()), dead_dims=int((Z.var(0) < 1e-6).sum()),
               norm_mean=float(np.linalg.norm(Z, axis=1).mean()), pairwise_cos=float(S[np.triu_indices(len(Z), 1)].mean()),
               cov_offdiag_share=float(np.linalg.norm(off) / (np.linalg.norm(C) + 1e-12)))
    if labels is not None:
        out["class_ratio"] = {}
        for t, y in labels.items():
            y = y[idx]; D = 1 - S; same = y[:, None] == y[None, :]; o = ~np.eye(len(y), dtype=bool)
            out["class_ratio"][t] = float(D[same & o].mean() / max(D[~same].mean(), 1e-12))
    return out


def _train_critic(U, Rr, Uv, Rv, device, steps, bs, seed):
    torch.manual_seed(seed)
    d = U.shape[1]
    cr = CLUBInfoNCECritic(d, Rr.shape[1], 512, 1, "relu").to(device)
    opt = torch.optim.Adam(cr.parameters(), lr=3e-4)
    U_, R_ = torch.tensor(U, device=device).float(), torch.tensor(Rr, device=device).float()
    rng = np.random.default_rng(seed)
    curve = []
    for s in range(steps):
        i = torch.tensor(rng.choice(len(U), bs, replace=False), device=device)
        loss = cr.learning_loss(U_[i], R_[i]); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(cr.parameters(), 1.0); opt.step()
        if s % max(1, steps // 10) == 0 or s == steps - 1:
            curve.append(float(loss))
    return cr.eval(), curve


@torch.no_grad()
def _club_estimate(cr, U, Rr, device, bs, seed=0):
    bs = min(bs, len(U))                       # small splits (Trifeature validation = 200 rows): the batch cannot exceed the split
    rng = np.random.default_rng(seed); vals, ll = [], []
    for _ in range(max(1, min(20, len(U) // bs))):
        i = rng.choice(len(U), bs, replace=False)
        u, r = torch.tensor(U[i], device=device).float(), torch.tensor(Rr[i], device=device).float()
        vals.append(float(cr(u, r))); ll.append(float(cr.learning_loss(u, r)))
    return float(np.mean(vals)), float(np.mean(ll))


@torch.no_grad()
def _pair_auc(cr, U, Rr, device, n=1000, seed=0):
    """critic score on true pairs vs shuffled pairs (AUC 0.5 = cannot tell them apart)."""
    rng = np.random.default_rng(seed); i = rng.choice(len(U), min(n, len(U)), replace=False); p = rng.permutation(len(i))
    u, r = torch.tensor(U[i], device=device).float(), torch.tensor(Rr[i], device=device).float()
    pos = cr._f(torch.cat([r, u], -1)).squeeze(-1).cpu().numpy(); neg = cr._f(torch.cat([r, u[p]], -1)).squeeze(-1).cpu().numpy()
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def critic_reliability(U_tr, R_tr, U_va, R_va, device, steps=1500):
    """the trained STEER critics were never saved: fit fresh critics (STEER's class / optimiser) and audit them."""
    out = {}
    for seed in (0, 1):
        cr, curve = _train_critic(U_tr, R_tr, U_va, R_va, device, steps, 128, seed)
        est128, ll_va = _club_estimate(cr, U_va, R_va, device, 128, seed)
        est512, _ = _club_estimate(cr, U_va, R_va, device, 512, seed)
        _, ll_tr = _club_estimate(cr, U_tr, R_tr, device, 128, seed)
        out[f"seed{seed}"] = dict(train_curve=curve, train_infonce_loss=ll_tr, val_infonce_loss=ll_va, club_val_bs128=est128, club_val_bs512=est512,
                                  pair_auc_val=_pair_auc(cr, U_va, R_va, device, seed=seed),
                                  infonce_bound_bits_val=(math.log(128) - ll_va) / math.log(2))
    rng = np.random.default_rng(7); d = U_tr.shape[1]; n = len(U_tr)
    X = rng.standard_normal((n, d)).astype(np.float32); Yi = rng.standard_normal((n, d)).astype(np.float32)
    W = rng.standard_normal((d, d)).astype(np.float32) / math.sqrt(d); Yd = X @ W + 0.5 * rng.standard_normal((n, d)).astype(np.float32)
    h = n // 2                                     # controls are trained on one half and scored on the other (held out)
    for tag, Y in (("control_independent", Yi), ("control_dependent", Yd)):
        cr, _ = _train_critic(X[:h], Y[:h], X[h:], Y[h:], device, steps, 128, 0)
        est, ll = _club_estimate(cr, X[h:], Y[h:], device, 128, 0)
        out[tag] = dict(club=est, infonce_loss=ll, pair_auc=_pair_auc(cr, X[h:], Y[h:], device))
    return out
