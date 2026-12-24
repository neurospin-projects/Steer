"""steer_exp50_heads: the Balanced B penalties with CONTINUOUS cross-modal conditioning instead of k-means groups.
For a head z of one modality and the detached shared representation c of the OTHER modality (centroid), on one batch (two views per image):
    p_ij  proportional to  exp(-|c_i - c_j|^2 / (2 med_c / 16)),   zero between views of the same image,   each row sums to 1      (width: the narrowest of the three Balanced B scales)
    V = 1 - mean_i mean_j K_ij  (different images),     W = 1 - mean_i sum_j p_ij K_ij = variance of z that remains once c is known,     B = V - W = variance of z explained by c
D_W = W / (V + eps) for r1, r2;   D_B = B / (V + eps) for u1, u2.   K = Balanced B kernel (half Gaussian mixture, half squared polynomial).
With p_ij constant inside hard groups, W is exactly the one of steer_exp50; if c says nothing about z, B is 0 on average."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "steer_exp50"))
from removal import gram, sqdist, median_sqdist, coefficient, KIND, RHO, SCALES, EPS      # noqa: E402,F401

WIDTH = min(SCALES)


def neighbours(c, image, med):
    d = (-sqdist(c.detach()) / (2 * WIDTH * med)).masked_fill(image[:, None] == image[None], float("-inf")); return d.softmax(1)


def decompose(K, p, image):
    ok = (image[:, None] != image[None]).to(K.dtype); V = 1 - ((K * ok).sum(1) / ok.sum(1)).mean(); W = 1 - (p * K).sum(1).mean(); return V, W, V - W


def penalty(z, p, image, med, kernel, kind):
    V, W, B = decompose(gram(z, med, kernel), p, image); return (W if kind == "W" else B) / (V + EPS), dict(V=V, W=W, B=B)
