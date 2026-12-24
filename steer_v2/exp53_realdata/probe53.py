"""Exp53/58 linear probes on frozen features, on the GPU. Per-block L2 normalisation -> concatenation -> standardisation on the labelled training rows -> logistic regression with balanced class weights (the class shares go from 2 % to 50 %), C in {0.01, 0.1, 1, 10}. Newton iterations: the exact optimum, checked against scikit-learn in check53.py.
Labelled subsets and cross-validation folds contain whole videos (MOSEI); UR-FUNNY has no grouping variable."""
import numpy as np
import torch

CS = (.01, .1, 1., 10.)


def join(blocks):
    return torch.cat([torch.nn.functional.normalize(b.double(), dim=1) for b in blocks], 1)


def order(group, seed):
    """a random order of the videos; every prefix is nested in the longer ones"""
    u, g = np.unique(group, return_inverse=True); r = np.random.default_rng(seed).permutation(len(u)); return np.argsort(r[g], kind="stable"), g, r


def subset(group, frac, seed):
    if frac >= 1:
        return np.arange(len(group))
    o, g, _ = order(group, seed); n = int(round(frac * len(group))); last = g[o[n - 1]]; return np.sort(np.concatenate([o[:n], [j for j in o[n:n + 200] if g[j] == last]]).astype(int))      # the last video is completed


def folds(group, seed, k=5):
    u, g = np.unique(group, return_inverse=True); return (np.random.default_rng(1000 + seed).permutation(len(u)) % k)[g]


def logistic(X, y, cs=CS, iters=40):
    """X (n, d) standardised, y (tasks, n) 0/1 -> weights (tasks, C, d), intercepts (tasks, C). min 0.5 |w|^2 + C sum_i s_i log(1 + exp(-+ z_i)), s balanced"""
    n, d = X.shape; X1 = torch.cat([X, torch.ones(n, 1, dtype=X.dtype, device=X.device)], 1); T = len(y); Y = y.to(X.dtype)[:, None]; pos = Y.sum(-1, keepdim=True).clamp(min=1); neg = (n - Y.sum(-1, keepdim=True)).clamp(min=1); sw = torch.where(Y > 0, n / (2 * pos), n / (2 * neg)) * torch.tensor(cs, dtype=X.dtype, device=X.device)[None, :, None]
    b = torch.zeros(T, len(cs), d + 1, dtype=X.dtype, device=X.device); reg = torch.ones(d + 1, dtype=X.dtype, device=X.device); reg[-1] = 1e-10; f = lambda b_: .5 * (reg * b_ * b_).sum(-1) + (sw * (torch.nn.functional.softplus(b_ @ X1.T) - Y * (b_ @ X1.T))).sum(-1); old = f(b)      # noqa: E731
    for _ in range(iters):
        p = torch.sigmoid(b @ X1.T); g = reg * b + (sw * (p - Y)) @ X1; w = (sw * p * (1 - p)).flatten(0, 1); H = torch.stack([(X1 * q[:, None]).T @ X1 for q in w]) + torch.diag(reg); s = torch.linalg.solve(H, g.flatten(0, 1)[..., None])[..., 0].view_as(b); t = torch.ones_like(old)
        for _ in range(12):
            new = f(b - t[..., None] * s); bad = new > old + 1e-9 * old.abs()
            if not bool(bad.any()):
                break
            t = torch.where(bad, t / 2, t)
        b = b - t[..., None] * s; done = float((old - new).abs().max()) < 1e-8 * float(old.abs().max()); old = new
        if done:
            break
    return b[..., :-1], b[..., -1]


def auroc(y, s):
    """y, s: (..., n), same shape"""
    q = s.sort(-1).values.contiguous(); s = s.contiguous(); r = (torch.searchsorted(q, s, right=False) + torch.searchsorted(q, s, right=True) + 1).to(s.dtype) / 2      # mean rank of ties
    P = y.sum(-1); return ((r * y).sum(-1) - P * (P + 1) / 2) / (P * (y.shape[-1] - P)).clamp(min=1)


def metrics(y, s):
    p = (s > 0).to(s.dtype); y = y.to(s.dtype).expand_as(s); tp, tn, fp, fn = (y * p).sum(-1), ((1 - y) * (1 - p)).sum(-1), ((1 - y) * p).sum(-1), (y * (1 - p)).sum(-1); f = lambda a, b, c: 2 * a / (2 * a + b + c).clamp(min=1)      # noqa: E731
    return dict(bal=(tp / (tp + fn).clamp(min=1) + tn / (tn + fp).clamp(min=1)) / 2, acc=(tp + tn) / y.shape[-1], f1=(f(tp, fp, fn) + f(tn, fn, fp)) / 2, auc=auroc(y, s), ce=torch.nn.functional.binary_cross_entropy_with_logits(s, y, reduction="none").mean(-1))


def standard(A):
    mu, sd = A.mean(0), A.std(0, unbiased=False); sd = torch.where(sd > 1e-10, sd, torch.ones_like(sd)); return lambda z: (z - mu) / sd


def fit_eval(A, ya, evals, cs=CS, group=None, cv_seed=None):
    """A (n, d) features of the labelled rows, ya (tasks, n); evals {name: (X, y)} -> {name: {metric: (tasks, C)}}, scores {name: (tasks, C, rows)}; with cv_seed also 'cv' (pooled 5-fold predictions inside the labelled rows)"""
    t = standard(A); w, b = logistic(t(A), ya, cs); S = {k: w @ t(X).T + b[..., None] for k, (X, _) in evals.items()}; M = {k: metrics(evals[k][1][:, None], s) for k, s in S.items()}
    if cv_seed is not None:
        f = torch.as_tensor(folds(group, cv_seed), device=A.device); s = torch.zeros(len(ya), len(cs), len(A), dtype=A.dtype, device=A.device)
        for k in range(5):
            a, v = f != k, f == k; t = standard(A[a]); w, b = logistic(t(A[a]), ya[:, a], cs); s[..., v] = w @ t(A[v]).T + b[..., None]
        M["cv"] = metrics(ya[:, None], s)
    return M, S
