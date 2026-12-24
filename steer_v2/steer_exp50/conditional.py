"""steer_exp50 C, D: the Balanced B penalties with CONTINUOUS cross-modal conditioning instead of k-means groups.
z = one head, c = detached shared representation of the OTHER modality at the centroid preference, one batch (two views per image):
    p_ij proportional to exp(-|c_i - c_j|^2 / (2 s_i^2)),  zero between views of the same image,  rows sum to 1
    s_i: bisection, no labels, so that EVERY row has the same effective number of neighbours 1 / sum_j p_ij^2 = FRAC x (rows of other images); no neighbourhood can be a singleton or uniform
    V = 1 - mean_i mean_j K_ij (other images)     total
    W = 1 - mean_i sum_j p_ij K_ij                within: variance of z that remains when c is known
    B = V - W                                     between: variance of z explained by c
D_W = W / (V + eps) for r1, r2;   D_B = B / (V + eps) for u1, u2;   K = Balanced B kernel. If p_ij is constant inside hard groups, W is exactly that of steer_exp50 B. If c says nothing about z, E[B] = 0."""
import torch

from removal import gram, sqdist, median_sqdist, coefficient, KIND, RHO, EPS      # noqa: F401

FRAC = 1 / 16                                                       # 8 of 128 images


@torch.no_grad()
def neighbours(c, image, frac=FRAC, iters=40):
    c = torch.nn.functional.normalize(c.detach().double(), dim=1); own = image[:, None] == image[None]; d = sqdist(c).masked_fill(own, float("inf")); d = d - d.amin(1, keepdim=True); d = d / (d.masked_fill(own, 0).sum(1, keepdim=True) / (~own).sum(1, keepdim=True) + 1e-30); target = frac * (~own).sum(1, keepdim=True)
    lo, hi = (torch.full((len(c), 1), v, dtype=torch.double, device=c.device) for v in (-14.0, 6.0))      # log s^2, in units of the mean distance of the row: works at any scale;  the effective number grows with s
    for _ in range(iters):
        t = (lo + hi) / 2; small = 1 / (-d / (2 * t.exp())).softmax(1).pow(2).sum(1, keepdim=True) < target; lo, hi = torch.where(small, t, lo), torch.where(small, hi, t)
    return (-d / (2 * ((lo + hi) / 2).exp())).softmax(1)


def decompose(K, p, image):
    ok = (image[:, None] != image[None]).to(K.dtype); V = 1 - ((K * ok).sum(1) / ok.sum(1)).mean(); W = 1 - (p * K).sum(1).mean(); return V, W, V - W


def penalty(z, p, image, med, kernel, kind):
    V, W, B = decompose(gram(z, med, kernel), p, image); return (W if kind == "W" else B) / (V + EPS), dict(V=V, W=W, B=B)


def shuffled(p, n, gen):
    """control: the neighbourhoods of a random other image (both views together)"""
    q = torch.randperm(n, generator=gen, device=p.device); q = torch.cat([q, q + n]); return p[q][:, q]


@torch.no_grad()
def quality(nb, n):
    """label-free description: effective neighbours; overlap sum_j min(p, p') between the two views of an image and between the two modalities, with its value for unrelated images"""
    o = {}; g = torch.Generator(next(iter(nb.values())).device).manual_seed(0); ov = lambda a, b: float(torch.minimum(a, b).sum(1).mean())      # noqa: E731
    im = lambda p: p[:, :n] + p[:, n:]                              # noqa: E731    mass per image
    for k, p in nb.items():
        e = 1 / p.pow(2).sum(1); o |= {f"neighbours_min/M{k}": float(e.min()), f"neighbours_mean/M{k}": float(e.mean()), f"neighbours_max/M{k}": float(e.max()), f"overlap_two_views/M{k}": ov(im(p)[:n], im(p)[n:]), f"overlap_two_views_chance/M{k}": ov(im(p)[:n], im(shuffled(p, n, g))[n:])}
    return o | {"overlap_modalities": ov(im(nb[1]), im(nb[2])), "overlap_modalities_chance": ov(im(nb[1]), im(shuffled(nb[2], n, g)))}
