"""Exp67 linear probes on frozen features. Same probe as the earlier real-data experiments (each block L2-normalised, joined, standardised on the labelled rows, L2-regularised logistic regression with balanced class weights), solved for all genres and all C at once with L-BFGS on the GPU.
Selection criterion and main metric per genre: average precision (AP). Also AUROC, and F1 at a threshold chosen on the selection scores (validation, or out-of-fold predictions inside the labelled rows)."""
import numpy as np
import torch

CS = (1e-4, 1e-3, .01, .1, 1.); BUDGETS = {1.0: (0,), .25: (0, 1, 2), .10: (0, 1, 2), .05: (0, 1, 2)}; MIN_POS = 20      # a genre is scored at a budget only with 20 labelled positives in every subset


def join(blocks):
    return torch.cat([torch.nn.functional.normalize(b.double(), dim=1) for b in blocks], 1)


def subset(n, frac, k):
    """nested random subsets of the training films, the same for every model"""
    return np.arange(n) if frac >= 1 else np.sort(np.random.default_rng([67, k]).permutation(n)[:int(round(frac * n))])


def logistic(X, y, cs=CS, iters=300, tol=1e-5, mem=10):
    """X (n, d), y (tasks, n) -> weights (tasks, C, d), intercepts. min .5 |w|^2 + C sum_i s_i log-loss_i, s balanced (scikit-learn, class_weight='balanced')"""
    n, d = X.shape; X = torch.cat([X, torch.ones(n, 1, dtype=X.dtype, device=X.device)], 1); Y = y.to(X.dtype).repeat_interleave(len(cs), 0); c = torch.tensor(cs, dtype=X.dtype, device=X.device).repeat(len(y))[:, None]; p = Y.sum(1, keepdim=True).clamp(min=1); sw = c * torch.where(Y > 0, n / (2 * p), n / (2 * (n - p).clamp(min=1))); reg = torch.ones(d + 1, dtype=X.dtype, device=X.device); reg[-1] = 0

    def fg(b):
        z = b @ X.T; return .5 * (reg * b * b).sum(1) + (sw * (torch.nn.functional.softplus(z) - Y * z)).sum(1), reg * b + (sw * (torch.sigmoid(z) - Y)) @ X
    b = torch.zeros(len(Y), d + 1, dtype=X.dtype, device=X.device); f, g = fg(b); g0 = g.norm(dim=1).clamp(min=1e-12); S, G, R = [], [], []
    for _ in range(iters):
        q, al = g.clone(), []
        for s, t, r in zip(reversed(S), reversed(G), reversed(R)):
            a = r * (s * q).sum(1, keepdim=True); q = q - a * t; al.append(a)
        q = q * ((S[-1] * G[-1]).sum(1, keepdim=True) / (G[-1] ** 2).sum(1, keepdim=True).clamp(min=1e-30) if S else 1 / g.norm(dim=1, keepdim=True).clamp(min=1e-12))
        for s, t, r, a in zip(S, G, R, reversed(al)):
            q = q + s * (a - r * (t * q).sum(1, keepdim=True))
        gd = (g * q).sum(1); q = torch.where((gd > 0)[:, None], q, g); gd = (g * q).sum(1); t = torch.ones_like(f)
        for _ in range(25):
            nb = b - t[:, None] * q; nf, ng = fg(nb); bad = nf > f - 1e-4 * t * gd + 1e-10 * f.abs()
            if not bool(bad.any()):
                break
            t = torch.where(bad, t / 2, t)
        keep = ~bad; nb = torch.where(keep[:, None], nb, b); ng = torch.where(keep[:, None], ng, g); s, u = nb - b, ng - g; sy = (s * u).sum(1, keepdim=True); S.append(s); G.append(u); R.append(torch.where(sy > 1e-14, 1 / sy.clamp(min=1e-14), torch.zeros_like(sy))); b, f, g = nb, torch.where(keep, nf, f), ng
        if len(S) > mem:
            S.pop(0); G.pop(0); R.pop(0)
        if bool((g.norm(dim=1) < tol * g0).all()):
            break
    b = b.view(len(y), len(cs), d + 1); return b[..., :-1], b[..., -1]


def ap(y, s):
    """average precision (scikit-learn definition without ties). y broadcastable to s (..., n)"""
    o = s.argsort(-1, descending=True); t = torch.gather(y.to(s.dtype).expand_as(s), -1, o); c = t.cumsum(-1); return (c / torch.arange(1, s.shape[-1] + 1, device=s.device, dtype=s.dtype) * t).sum(-1) / c[..., -1].clamp(min=1)


def auroc(y, s):
    r = s.argsort(-1).argsort(-1).to(s.dtype) + 1; y = y.to(s.dtype).expand_as(s); P = y.sum(-1); return ((r * y).sum(-1) - P * (P + 1) / 2) / (P * (y.shape[-1] - P)).clamp(min=1)


def best_threshold(y, s):
    """threshold with the best F1"""
    v, o = s.sort(-1, descending=True); t = torch.gather(y.to(s.dtype).expand_as(s), -1, o); c = t.cumsum(-1); k = torch.arange(1, s.shape[-1] + 1, device=s.device, dtype=s.dtype); j = (2 * c / (k + c[..., -1:])).argmax(-1, keepdim=True); n = (j + 1).clamp(max=s.shape[-1] - 1); return ((torch.gather(v, -1, j) + torch.gather(v, -1, n)) / 2)[..., 0]


def f1(y, p):
    y = y.to(torch.float64).expand_as(p); p = p.double(); return 2 * (y * p).sum(-1) / (y.sum(-1) + p.sum(-1)).clamp(min=1)


def standard(A):
    mu, sd = A.mean(0), A.std(0, unbiased=False); sd = torch.where(sd > 1e-10, sd, torch.ones_like(sd)); return lambda z: (z - mu) / sd


def fit(A, ya, evals, cs=CS, cv=None):
    """scores {name: (tasks, C, rows)}; with cv = k also 'cv': out-of-fold scores inside the labelled rows (5 folds)"""
    t = standard(A); w, b = logistic(t(A), ya, cs); S = {k: w @ t(X).T + b[..., None] for k, X in evals.items()}
    if cv is not None:
        f = torch.as_tensor(np.random.default_rng([670, cv]).permutation(len(A)) % 5, device=A.device); s = torch.zeros(len(ya), len(cs), len(A), dtype=A.dtype, device=A.device)
        for k in range(5):
            a, v = f != k, f == k; t = standard(A[a]); w, b = logistic(t(A[a]), ya[:, a], cs); s[..., v] = w @ t(A[v]).T + b[..., None]
        S["cv"] = s
    return S
