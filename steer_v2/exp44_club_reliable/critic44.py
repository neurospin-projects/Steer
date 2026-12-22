"""Exp44 critic utilities: the original FactorCL CLUBInfoNCECritic (pareto_ssl/factorcl.py, verified bit-identical in Exp42)
fitted on CACHED frozen representations, convergence of a reference critic, and the two reliability criteria.

Conventions (Exp27, unchanged):
  critic(x = u, y = r)        CLUB estimate  = mean_i T(r_i, u_i) - mean_ij T(r_i, u_j)          (factorcl.py forward)
  critic.learning_loss(u, r)  InfoNCE loss   = -( mean_i T_ii - mean_i logsumexp_j T_ij + log B )
  penalty                     beta * clamp(CLUB, min=0)  (train.py:434-437); the signed estimate is logged separately
Directions (cross-modal, Exp44): dir "12" = CLUB(u1, sg r2) ; dir "21" = CLUB(u2, sg r1).
No factor label is read anywhere in this module.
"""
import math

import numpy as np
import torch

from pareto_ssl.factorcl import CLUBInfoNCECritic

DIRS = {"12": ("u1", "r2", "proj_u1"), "21": ("u2", "r1", "proj_u2")}
HIDDEN, LAYERS = 512, 1          # mlp(512+... -> 512) ReLU (512 -> 512) ReLU (512 -> 1): factorcl.mlp(.., 512, 1, layers=1, "relu")
LR = 1e-4                        # Adam, constant (spec; Exp27 used 3e-4 cosine-decayed with the encoder: documented in the protocol)


def new_critic(dim_u, dim_r, seed, device):
    with torch.random.fork_rng(devices=[device] if str(device).startswith("cuda") else []):
        torch.manual_seed(seed)
        c = CLUBInfoNCECritic(dim_u, dim_r, HIDDEN, LAYERS, "relu").to(device)
    return c, torch.optim.Adam(c.parameters(), lr=LR)


class Pool:
    """Cached frozen representations of augmented TRAINING views: h (for u = proj_u(h)) and r (frozen shared heads).
    Rows of held-out pair indices form the label-free critic-validation subset (fixed batches)."""
    def __init__(self, h1, h2, r1, r2, idx, val_pairs, batch, gen_seed):
        self.h = {"u1": h1, "u2": h2}
        self.r = {"r1": r1, "r2": r2}
        isval = torch.isin(idx, val_pairs.to(idx.device))
        self.tr = torch.nonzero(~isval).squeeze(1)
        va = torch.nonzero(isval).squeeze(1)
        g = torch.Generator().manual_seed(gen_seed)
        va = va[torch.randperm(len(va), generator=g).to(va.device)]
        self.val_batches = [va[i:i + batch] for i in range(0, len(va) - batch + 1, batch)]
        self.batch = batch
        self.g = torch.Generator().manual_seed(gen_seed + 1)
        self.u = {}

    @torch.no_grad()
    def refresh_u(self, m):
        """Critic inputs at the CURRENT unique heads (called after every unique-head block)."""
        self.u = {"u1": m["proj_u1"](self.h["u1"]), "u2": m["proj_u2"](self.h["u2"])}

    def sample(self):
        return self.tr[torch.randint(len(self.tr), (self.batch,), generator=self.g).to(self.tr.device)]


def critic_update(c, opt, pool, d):
    uk, rk, _ = DIRS[d]
    i = pool.sample()
    opt.zero_grad(set_to_none=True)
    loss = c.learning_loss(pool.u[uk][i], pool.r[rk][i])
    loss.backward(); opt.step()
    return float(loss)


@torch.no_grad()
def val_loss(c, pool, d):
    uk, rk, _ = DIRS[d]
    return float(np.mean([float(c.learning_loss(pool.u[uk][b], pool.r[rk][b])) for b in pool.val_batches]))


@torch.no_grad()
def club_val(c, pool, d):
    uk, rk, _ = DIRS[d]
    v = [float(c(pool.u[uk][b], pool.r[rk][b])) for b in pool.val_batches]
    return float(np.mean(v)), float(np.mean([x < 0 for x in v]))


def fit_converged(c, opt, pool, d, max_updates, eval_every=50, patience=10, tol=0.005):
    """Train until the held-out InfoNCE loss has not improved by > tol nats for `patience` evaluations, then RESTORE the
    best-validation weights (early stopping: the cached pool is finite and the critic can overfit it).
    Returns (converged, n_updates, best_val, history[(updates, train, val)])."""
    import copy
    best, since, hist, tr = val_loss(c, pool, d), 0, [], []
    best_state = copy.deepcopy(c.state_dict())
    hist.append((0, float("nan"), best))
    n, conv = 0, False
    while n < max_updates:
        for _ in range(eval_every):
            tr.append(critic_update(c, opt, pool, d)); n += 1
        v = val_loss(c, pool, d)
        hist.append((n, float(np.mean(tr[-eval_every:])), v))
        if v < best - tol:
            best, since, best_state = v, 0, copy.deepcopy(c.state_dict())
        else:
            since += 1
        if since >= patience:
            conv = True
            break
    c.load_state_dict(best_state)
    return conv, n, best, hist


def _grads(c, m, pool, d, b):
    """d CLUB / d u (rows) and d CLUB / d theta_u (unique-head parameters) on validation batch b. Critic parameters get no grad."""
    uk, rk, hk = DIRS[d]
    req = [p.requires_grad for p in c.parameters()]
    for p in c.parameters():
        p.requires_grad_(False)
    u = pool.u[uk][b].detach().clone().requires_grad_(True)
    gu, = torch.autograd.grad(c(u, pool.r[rk][b]), u)
    # u is L2-normalised by its head: only the component tangent to the sphere can move it, the radial part is discarded by
    # the normalisation Jacobian (and inflates raw cosines). Compare the tangential component.
    gu = gu - (gu * u.detach()).sum(1, keepdim=True) * u.detach()
    head = m[hk]
    ps = list(head.parameters())
    rq = [p.requires_grad for p in ps]
    for p in ps:
        p.requires_grad_(True)
    gp = torch.autograd.grad(c(head(pool.h[uk][b]), pool.r[rk][b]), ps)
    for p, r_ in zip(ps, rq):
        p.requires_grad_(r_)
    for p, r_ in zip(c.parameters(), req):
        p.requires_grad_(r_)
    return gu.flatten(), torch.cat([g.flatten() for g in gp])


NEAR_ZERO = 1e-7


def agreement(c_a, c_b, m, pool, d):
    """Directional agreement of critic a against critic b on identical validation batches.
    Batches where either gradient norm is < NEAR_ZERO are excluded from cosines/ratios and counted."""
    cu, cp, ru, rp, nz = [], [], [], [], 0
    for b in pool.val_batches:
        ga_u, ga_p = _grads(c_a, m, pool, d, b)
        gb_u, gb_p = _grads(c_b, m, pool, d, b)
        if min(float(ga_u.norm()), float(gb_u.norm()), float(ga_p.norm()), float(gb_p.norm())) < NEAR_ZERO:
            nz += 1; continue
        cu.append(float(torch.nn.functional.cosine_similarity(ga_u, gb_u, dim=0)))
        cp.append(float(torch.nn.functional.cosine_similarity(ga_p, gb_p, dim=0)))
        ru.append(float(ga_u.norm() / gb_u.norm())); rp.append(float(ga_p.norm() / gb_p.norm()))
    f = lambda x: float(np.mean(x)) if x else float("nan")          # noqa: E731
    return dict(cos_u=f(cu), cos_param=f(cp), cos_param_min=float(np.min(cp)) if cp else float("nan"),
                ratio_u=f(ru), ratio_param=f(rp), n_batches=len(cu), n_near_zero=nz)


COS_MIN, RATIO_LO, RATIO_HI, LOSS_TOL = 0.7, 0.5, 2.0, 0.1


def agree_ok(a):
    return (a["n_batches"] > 0 and a["cos_u"] >= COS_MIN and a["cos_param"] >= COS_MIN
            and RATIO_LO <= a["ratio_param"] <= RATIO_HI and RATIO_LO <= a["ratio_u"] <= RATIO_HI)


def gate(main, refs, m, pool, d):
    """Criterion A (held-out loss within LOSS_TOL nats of the best converged reference) and criterion B (agreement with EVERY reference)."""
    vm = val_loss(main, pool, d)
    vr = [val_loss(r, pool, d) for r in refs]
    ags = [agreement(main, r, m, pool, d) for r in refs]
    A = vm <= min(vr) + LOSS_TOL
    B = all(agree_ok(x) for x in ags)
    mean = lambda k: float(np.mean([x[k] for x in ags]))           # noqa: E731
    return A and B, dict(val_main=vm, val_ref_best=min(vr), val_gap=vm - min(vr), A=float(A), B=float(B),
                         cos_u=mean("cos_u"), cos_param=mean("cos_param"), ratio_u=mean("ratio_u"), ratio_param=mean("ratio_param"),
                         n_near_zero=sum(x["n_near_zero"] for x in ags))


@torch.no_grad()
def auc(c, pool, d):
    """Secondary diagnostic only (never a gate): positives T_ii vs off-diagonal T_ij on validation batches."""
    from sklearn.metrics import roc_auc_score
    uk, rk, _ = DIRS[d]
    s, y = [], []
    for b in pool.val_batches:
        u, r = pool.u[uk][b], pool.r[rk][b]
        B = len(b)
        T = c._f(torch.cat([r.unsqueeze(1).expand(B, B, -1), u.unsqueeze(0).expand(B, B, -1)], -1)).squeeze(-1)
        s.append(T.flatten().cpu()); y.append(torch.eye(B).flatten())
    return float(roc_auc_score(torch.cat(y).numpy(), torch.cat(s).numpy()))


def nats_floor(batch):
    return -math.log(batch)
