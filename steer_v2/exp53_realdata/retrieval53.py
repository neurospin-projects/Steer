"""Exp53 part 4: does a shared model match the two modalities by content, or by sequence length?
Losses in fixed batches of 128 (5 fixed permutations): the true partner; the partner replaced by a random sample; by another sample of the SAME length; by one of a similar length (within 2). The negatives stay those of the batch.
    length_share = (L_random - L_same_length) / (L_random - L_true): the part of the gain over a random partner that a stranger of equal length already gives
Retrieval of the true partner among 32 candidates (5 fixed draws), chance 1/32: random negatives; negatives of EXACTLY the same length; the same and from other videos; 8 candidates from the SAME video (chance 1/8; MOSEI). Both directions."""
import math

import numpy as np
import torch

TAU, KN, DRAWS = 0.1, 31, 5


def _boot(v, group, n=2000, seed=0):
    """95 % interval of the mean of v (rows), resampling whole videos"""
    u, g = np.unique(group, return_inverse=True); s, c = np.bincount(g, v), np.bincount(g); W = np.random.default_rng(seed).multinomial(len(u), np.ones(len(u)) / len(u), n); m = W @ s / np.maximum(W @ c, 1); return [float(q) for q in np.quantile(m, [.025, .975])]


def partner(length, group, i, kind, g):
    ok = np.arange(len(length)) != i
    if kind == "same":
        ok &= length == length[i]
    if kind == "similar":
        ok &= np.abs(length - length[i]) <= 2
    c = np.flatnonzero(ok); return g.choice(c) if len(c) else -1


def sets(length, group, mode, seed):
    """anchors and their negatives (anchors x K). Anchors without enough candidates are left out"""
    g = np.random.default_rng([seed, 5]); A, N = [], []; k = 7 if mode == "video" else KN
    for i in range(len(length)):
        ok = np.arange(len(length)) != i
        if mode in ("equal", "equal_other_video"):
            ok &= length == length[i]
        if mode == "equal_other_video":
            ok &= group != group[i]
        if mode == "video":
            ok &= group == group[i]
        c = np.flatnonzero(ok)
        if len(c) >= k:
            A.append(i); N.append(g.choice(c, k, replace=False))
    return np.array(A, int), np.array(N, int).reshape(-1, k)


class Retrieval:
    """all random choices are made once, from lengths and videos only: every model gets the same batches, partners and candidates"""
    def __init__(self, length, group, draws=DRAWS, batch=128):
        self.len, self.group = length, group; n = len(length); self.P = [np.random.default_rng([11, d]).permutation(n)[:n // batch * batch].reshape(-1, batch) for d in range(draws)]; self.R = {k: [np.array([partner(length, group, i, k, np.random.default_rng([12, d, i])) for i in range(n)]) for d in range(draws)] for k in ("random", "same", "similar")}
        videos = len(np.unique(group)) < n; self.modes = ["random", "equal"] + (["equal_other_video", "video"] if videos else []); self.S = {m: [sets(length, group, m, d) for d in range(draws)] for m in self.modes}

    def __call__(self, z1, z2, ci=True):
        s = (z1.double() @ z2.double().T / TAU); n = len(s); o = {}
        for d_, S in (("vision_to_text", s), ("text_to_vision", s.T)):
            L = {k: [] for k in ("true", "random", "same", "similar")}
            for d, P in enumerate(self.P):
                for b in P:
                    ix = torch.as_tensor(b, device=S.device); B = S[ix][:, ix]; e = torch.eye(len(b), dtype=torch.bool, device=S.device); neg = torch.logsumexp(B.masked_fill(e, float("-inf")), 1)
                    for k in L:
                        j = torch.as_tensor(b if k == "true" else self.R[k][d][b], device=S.device); p = S[ix, j.clamp(min=0)]; l_ = torch.logaddexp(p, neg) - p; l_[j < 0] = float("nan"); L[k].append(torch.stack([ix.double(), l_]))
            V = {k: torch.cat(v, 1).cpu().numpy() for k, v in L.items()}; m = {k: float(np.nanmean(v[1])) for k, v in V.items()}; gain = m["random"] - m["true"]; o[d_] = dict(losses=m, chance_loss=math.log(len(self.P[0][0])), length_share=(m["random"] - m["same"]) / gain if gain > .05 else None, similar_share=(m["random"] - m["similar"]) / gain if gain > .05 else None, gain_over_random_partner=gain)
            x = V["same"][1] - V["true"][1]; ok = np.isfinite(x); o[d_]["content_gain"] = dict(value=float(x[ok].mean()), ci=_boot(x[ok], self.group[V["same"][0][ok].astype(int)]) if ci else None)
            for q, D in self.S.items():
                R = []
                for A, N in D:
                    if len(A):
                        a = torch.as_tensor(A, device=S.device); p = S[a, a][:, None]; c = S[a[:, None], torch.as_tensor(N, device=S.device)]; rank = 1 + (c > p).sum(1) + .5 * (c == p).sum(1); R.append(torch.stack([a.double(), (rank < 1.5).double(), (rank < 5.5).double(), 1 / rank, torch.logsumexp(torch.cat([p, c], 1), 1) - p[:, 0]]))
                if R:
                    v = torch.cat(R, 1).cpu().numpy(); k = self.S[q][0][1].shape[1] + 1; g = self.group[v[0].astype(int)]; o[d_][q] = dict(candidates=k, anchors=len(self.S[q][0][0]), share_of_samples=len(self.S[q][0][0]) / n, chance_top1=1 / k, chance_mrr=float(np.mean(1 / np.arange(1, k + 1))), chance_loss=math.log(k), **{nm: float(v[j].mean()) for j, nm in ((1, "top1"), (2, "top5"), (3, "mrr"), (4, "loss"))}, **({f"{nm}_ci": _boot(v[j], g) for j, nm in ((1, "top1"), (3, "mrr"))} if ci else {}))
        return o


def short(o):
    f = lambda d: f"share of length {'unstable' if d['length_share'] is None else round(d['length_share'], 2)}, " + ", ".join(f"{q} top-1 {100 * d[q]['top1']:.1f} % (chance {100 * d[q]['chance_top1']:.1f})" for q in ("random", "equal", "equal_other_video", "video") if q in d)      # noqa: E731
    return "; ".join(f"{k}: {f(v)}" for k, v in o.items())
