"""steer_exp50: kernel variance decomposition of one head on a TRAINING BATCH, and the gradient-balanced coefficient.

Exp51BAL computed V = W + B on 1,920 cached samples. Here the encoders train, so only the batch (128 pairs, two views) can carry gradient. The Exp51BAL formula on so few samples is
biased: a sample is compared with itself, and with the other view of its own image, inside its own group, so B > 0 even for random groups, and lowering B would fight the augmentation
positives. The same decomposition is therefore estimated WITHOUT pairs of the same image:
    s_ab = mean kernel between groups a and b over pairs of DIFFERENT images,   pi_a = share of group a in the batch
    V = 1 - sum_ab pi_a pi_b s_ab,    W = 1 - sum_a pi_a s_aa,    B = V - W = 1/2 sum_ab pi_a pi_b (s_aa + s_bb - 2 s_ab) = weighted unbiased squared MMD
D_W = W / (V + eps) for r1, r2;  D_B = B / (V + eps) for u1, u2.  Groups with fewer than two images in the batch are left out.  As the batch grows this is the Exp51BAL penalty."""
import numpy as np
import torch
import torch.nn.functional as F

SCALES, EPS = (1.0, 0.25, 0.0625), 1e-6
RHO, STEP_MAX, CAP = 0.5, 2.0, 10.0                                 # Exp51BAL
KIND = {"r1": "W", "r2": "W", "u1": "B", "u2": "B"}


def sqdist(z):
    z = z.double(); n = (z * z).sum(1); return (n[:, None] + n[None] - 2 * z @ z.T).clamp(min=0)


def median_sqdist(z):
    D = sqdist(z); i = torch.triu_indices(len(z), len(z), 1, device=z.device); return float(D[i[0], i[1]].median())


def gram(z, m, kernel):
    """unit-norm rows. gauss = mean of three Gaussians with sigma^2 = s m; poly2 = (z^T z')^2; combo = half of each"""
    z = z.double(); g = sum(torch.exp(-sqdist(z) / (2 * s * m)) for s in SCALES) / len(SCALES) if kernel != "poly2" else None
    p = (z @ z.T).pow(2) if kernel != "gauss" else None
    return g if kernel == "gauss" else p if kernel == "poly2" else 0.5 * p + 0.5 * g


def decompose(K, g, image):
    """K (n, n), g group of each row, image id of each row"""
    keep = torch.zeros(len(g), dtype=torch.bool, device=g.device)
    for c in torch.unique(g):
        i = g == c
        if len(torch.unique(image[i])) >= 2:
            keep |= i
    K, g, image = K[keep][:, keep], g[keep], image[keep]
    _, ix = torch.unique(g, return_inverse=True); A = F.one_hot(ix).to(K.dtype); ok = (image[:, None] != image[None]).to(K.dtype); pi = A.mean(0)
    s = (A.T @ (K * ok) @ A) / (A.T @ ok @ A); V = 1 - pi @ s @ pi; W = 1 - pi @ s.diagonal(); return V, W, V - W


def penalty(z, g, image, m, kernel, kind):
    V, W, B = decompose(gram(z, m, kernel), g, image); return (W if kind == "W" else B) / (V + EPS), dict(V=V, W=W, B=B)


def coefficient(acq, rem, old=None, first=None):
    """RHO x median acquisition gradient / median removal gradient (Exp51BAL), changed by at most x2 each time and never above 10 x the first value"""
    c = RHO * float(np.median(acq)) / (float(np.median(rem)) + 1e-8)
    return c if old is None else float(min(np.clip(c, old / STEP_MAX, old * STEP_MAX), CAP * first))
