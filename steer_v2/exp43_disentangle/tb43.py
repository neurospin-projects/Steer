"""Exp43 monitoring utilities: kernels / HSIC, representation health, retrieval, TensorBoard layout, compute stats.

Dependence estimators (all on a batch of n rows, X: (n, dx), Y: (n, dy)):
  Gaussian kernel  K_ij = exp(-||x_i - x_j||^2 / (2 sigma^2)), sigma fixed (calibrated once, see stage_b.calibrate)
  HSIC_b(X, Y)     = tr(K H L H) / (n - 1)^2                         (Gretton et al. 2005, biased V-statistic)
  nHSIC(X, Y)      = tr(K H L H) / sqrt(tr(K H K H) tr(L H L H))     (normalised HSIC = kernel CKA; in [0, 1])
  linear CKA       = ||Yc^T Xc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F)
nHSIC is invariant to a global rescaling of either kernel, so it cannot be lowered by shrinking the embedding norms or
by making the kernel matrix uniformly flat / spiky (the safeguard against trivial HSIC reduction). Raw HSIC_b is
logged next to it.
"""
import math
import os
import time

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------- kernels and HSIC
def sqdist(x):
    g = x @ x.T
    d = g.diag()
    return (d[:, None] + d[None] - 2 * g).clamp_min(0.0)


def gauss(x, sigma):
    return torch.exp(-sqdist(x) / (2.0 * sigma ** 2))


def center(k):
    return k - k.mean(0, keepdim=True) - k.mean(1, keepdim=True) + k.mean()


def hsic_terms(x, y, sx, sy):
    """(raw HSIC_b, normalised HSIC, kernel stats) with Gaussian kernels of fixed bandwidths sx, sy."""
    n = x.shape[0]
    K, L = gauss(x, sx), gauss(y, sy)
    Kc, Lc = center(K), center(L)
    kl, kk, ll = (Kc * Lc).sum(), (Kc * Kc).sum(), (Lc * Lc).sum()
    off = ~torch.eye(n, dtype=torch.bool, device=x.device)
    stats = {"K_offdiag_mean": K[off].mean(), "K_offdiag_std": K[off].std(), "L_offdiag_mean": L[off].mean(),
             "K_frac_near1": (K[off] > 0.99).float().mean(), "K_frac_near0": (K[off] < 0.01).float().mean()}
    return kl / (n - 1) ** 2, kl / torch.sqrt(kk * ll + 1e-12), stats


def nhsic(x, y, sx, sy):
    return hsic_terms(x, y, sx, sy)[1]


def median_sigma(x):
    """Median heuristic: sigma = median of the pairwise Euclidean distances (off-diagonal)."""
    d = sqdist(x).sqrt()
    n = d.shape[0]
    return float(d[~torch.eye(n, dtype=torch.bool, device=x.device)].median())


def linear_cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return float((y.T @ x).pow(2).sum() / ((x.T @ x).norm() * (y.T @ y).norm() + 1e-12))


# ----------------------------------------------------------------------------------------------- representation health
def erank(z):
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())), s


def health(pre, z, zb=None):
    """pre: head output before L2 normalisation; z: normalised output; zb: the second view (positive pairs)."""
    n = z.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=z.device)
    er, s = erank(z)
    sim = z @ z.T
    out = {"feature_norm_prenorm": float(pre.norm(dim=1).mean()), "feature_std": float(z.std(0).mean()), "erank": er,
           "dead_frac": float((z.std(0) < 1e-4).float().mean()), "mean_pairwise_cos": float(sim[off].mean()),
           "batch_variance": float(z.var(0).sum()), "top_sv_frac": float(s[0] / s.sum().clamp_min(1e-12))}
    if zb is not None:
        out["pos_sim"] = float((z * zb).sum(1).mean())
        out["neg_sim"] = float((z @ zb.T)[off].mean())
    return out, s


def top1(a, b):
    """Retrieval accuracy: row i of a retrieves row i of b among all rows of b (cosine)."""
    return float(((a @ b.T).argmax(1) == torch.arange(a.shape[0], device=a.device)).float().mean())


# ----------------------------------------------------------------------------------------------- gradients
def flat_norm(gs):
    return float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs if g is not None))) if gs else 0.0


def flat_cos(g1, g2):
    num = sum((a.float() * b.float()).sum() for a, b in zip(g1, g2) if a is not None and b is not None)
    return float(num / (flat_norm(g1) * flat_norm(g2) + 1e-20))


# ----------------------------------------------------------------------------------------------- compute
def gpu_stats(device):
    if not torch.cuda.is_available():
        return {}
    out = {"gpu_mem_alloc_GB": torch.cuda.memory_allocated(device) / 2 ** 30, "gpu_mem_peak_GB": torch.cuda.max_memory_allocated(device) / 2 ** 30}
    try:
        out["gpu_util_pct"] = float(torch.cuda.utilization(device))
    except Exception:          # pynvml missing: utilisation not available
        pass
    return out


def finite_or_raise(d, where):
    bad = [k for k, v in d.items() if isinstance(v, (float, int)) and not math.isfinite(v)]
    if bad:
        raise FloatingPointError(f"NaN/Inf at {where}: {bad}")


# ----------------------------------------------------------------------------------------------- TensorBoard
class TB:
    """Thin SummaryWriter wrapper: step-indexed tags as given, epoch-indexed copies under by_epoch/<tag>."""
    def __init__(self, logdir, layout=None):
        from torch.utils.tensorboard import SummaryWriter
        os.makedirs(logdir, exist_ok=True)
        self.w = SummaryWriter(logdir, flush_secs=30)
        if layout:
            self.w.add_custom_scalars(layout)
        self.t0 = time.time()

    def scalars(self, d, step, prefix=""):
        for k, v in d.items():
            if v is None:
                continue
            v = float(v)
            if math.isfinite(v):
                self.w.add_scalar(prefix + k, v, step)

    def epoch(self, d, ep):
        self.scalars(d, ep, prefix="by_epoch/")

    def hist(self, tag, x, step):
        self.w.add_histogram(tag, x.detach().float().cpu(), step)

    def text(self, tag, s, step=0):
        self.w.add_text(tag, s, step)

    def close(self):
        self.w.flush(); self.w.close()


LAYOUT_B = {"Constraint (HSIC vs target)": {
    "U1: nHSIC(u1, r2) vs epsilon_U1": ["Multiline", ["losses/HSIC_U1", "constraints/epsilon_U1"]],
    "U2: nHSIC(u2, r1) vs epsilon_U2": ["Multiline", ["losses/HSIC_U2", "constraints/epsilon_U2"]],
    "multipliers": ["Multiline", ["constraints/beta_U1", "constraints/beta_U2"]],
    "rho = ||beta grad D|| / ||grad L_U||": ["Multiline", ["grads/rho_U1", "grads/rho_U2"]],
    "cos(grad L_U, grad D)": ["Multiline", ["grads/cos_LU_D_U1", "grads/cos_LU_D_U2"]]},
    "Losses": {"contrastive vs chance": ["Multiline", ["losses/L_U1", "losses/L_U2", "losses/contrastive_chance_reference_U1",
                                                        "losses/contrastive_chance_reference_U2"]]}}
LAYOUT_A = {"Losses": {"train": ["Multiline", ["losses/L_R", "losses/L_U1", "losses/L_U2"]],
                       "validation": ["Multiline", ["val/L_R", "val/L_U1", "val/L_U2"]]},
            "Gradients": {"norms on intended groups": ["Multiline", ["grads/norm_L_R", "grads/norm_L_U1", "grads/norm_L_U2"]],
                          "base-encoder conflicts": ["Multiline", ["grads/cos_LR_LU1_base1", "grads/cos_LR_LU2_base2"]]}}
