"""Experiment 37: the two new unique-information objectives, shared by the MultiBench and the Trifeature trainers.

Residual (STEER V2-Residual):  L_Uk_res = mean_b || u_k(x_k, lambda) - stopgrad(e_k) ||^2
    u_k is the L2-normalised output of the (unchanged) unique head, so the frozen target e_k is mapped to the same unit
    sphere (train-standardised residual -> fixed dimension matching -> L2 normalisation, done once in prep37.py). With unit
    vectors the loss equals 2 - 2 cos(u_k, e_k): identical normalisation across dimensions and modalities. Both augmented
    views of a sample regress onto the same (unaugmented, lambda-independent) target; the loss is their mean.

Cross-covariance (STEER V2-Cov):  L_cov_k = || C_k ||_F^2 / (d_R d_U),  C_k = Rs_k^T Us_k / B
    Rs, Us = batch-standardised r_k, u_k (mean 0, variance floored at VAR_FLOOR, eps EPS). Every entry, diagonal included,
    is driven to 0 (a LINEAR dependence penalty, not an MI estimator). asym (primary): Rs_k = stopgrad(...), the shared head
    is a fixed reference; sym (control): gradients reach both heads.
"""
import torch
import torch.nn.functional as F

VAR_FLOOR, EPS = 1e-4, 1e-6


def residual_loss(u_a, u_b, target):
    """u_a, u_b: (B, d) L2-normalised unique-head outputs of the two views; target: (B, d) unit vectors (no gradient)."""
    t = target.detach()
    return 0.5 * (((u_a - t) ** 2).sum(1).mean() + ((u_b - t) ** 2).sum(1).mean())


def standardise(z):
    mu = z.mean(0, keepdim=True)
    var = z.var(0, unbiased=False, keepdim=True).clamp(min=VAR_FLOOR)
    return (z - mu) / torch.sqrt(var + EPS)


def cov_loss(r, u, mode="asym"):
    """r: (B, d_R) shared head, u: (B, d_U) unique head (same modality). Returns ||C||_F^2 / (d_R d_U)."""
    rs = standardise(r.detach() if mode == "asym" else r)
    us = standardise(u)
    C = rs.T @ us / r.shape[0]
    return (C ** 2).sum() / (r.shape[1] * u.shape[1])


def unit(x):
    return F.normalize(x, dim=-1)
