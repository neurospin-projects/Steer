"""Experiment 41 section 8: numerical checks of the linear residualisation theory (EXP41_THEORY.md), CPU, numpy only.

Model: h1 = A1 R + B1 U1 + n1,  h2 = A2 R + B2 U2 + n2 (R, U1, U2 independent, zero-mean, identity covariance unless stated).
Population cross-modal predictor P21 = C12 C22^+ (C12 = Cov(h1, h2), C22 = Cov(h2, h2)); residual e1 = h1 - P21 h2.
For each scenario, measured on held-out samples:
  shared_left   R^2 of R from e1 (linear)           -- shared information left in the residual
  unique_kept   R^2 of U1 from e1                   -- unique information preserved
  other_in      R^2 of U2 from e1                   -- information injected from the other modality
  theory        the closed-form prediction of the same three quantities (population covariances)
Scenarios (section 8):
  1 ideal        independent factors, A2 full column rank (R recoverable from h2), no noise
  2 imperfect    noise / partial observability of R in h2: R only partly predictable from h2
  3 correlated   Cov(R, U1) = rho != 0  /  Cov(R, U2) = rho != 0
  4 capacity     predictor restricted to a rank-k map (k < dim R)
  5 overfit      P21 fitted by least squares on n << dim samples (no regularisation) vs ridge
  6 preference   h depends on lambda: h1(l) = A1 R + s(l) B1 U1 (unique gain s); P21 fitted at one lambda, applied at another
    python3 steer_v2/exp41_cross_residual/theory41.py --out <json>
"""
import argparse
import json

import numpy as np

rng = np.random.default_rng(0)
dR, dU, D = 4, 4, 32


def r2(Y, X, lam=1e-6):
    """held-out linear R^2 of Y from X (ridge fitted on the first half)."""
    n = len(X) // 2
    Xc, Yc = X - X[:n].mean(0), Y - Y[:n].mean(0)
    W = np.linalg.solve(Xc[:n].T @ Xc[:n] + lam * np.eye(X.shape[1]), Xc[:n].T @ Yc[:n])
    res = Yc[n:] - Xc[n:] @ W
    return float(1 - (res ** 2).sum() / ((Yc[n:] - Yc[n:].mean(0)) ** 2).sum())


def sample(n, rho1=0.0, rho2=0.0, noise2=0.0, obsR2=1.0, s1=1.0, mats=None):
    A1, B1, A2, B2 = mats
    R = rng.normal(size=(n, dR)); U1 = rng.normal(size=(n, dU)); U2 = rng.normal(size=(n, dU))
    U1 = np.sqrt(1 - rho1 ** 2) * U1 + rho1 * R                  # Corr(R_j, U1_j) = rho1
    U2 = np.sqrt(1 - rho2 ** 2) * U2 + rho2 * R
    Rv = R.copy(); Rv[:, int(round(obsR2 * dR)):] = 0              # partial observability: only some R directions reach h2
    h1 = R @ A1.T + s1 * U1 @ B1.T
    h2 = Rv @ A2.T + U2 @ B2.T + noise2 * rng.normal(size=(n, D))
    return R, U1, U2, h1, h2


def fit_P(h1, h2, ridge=1e-6, rank=None):
    C22 = np.cov(h2.T); C12 = (h1 - h1.mean(0)).T @ (h2 - h2.mean(0)) / (len(h1) - 1)
    P = C12 @ np.linalg.pinv(C22 + ridge * np.eye(D))
    if rank is not None:                                           # reduced-rank regression (insufficient capacity)
        U, S, Vt = np.linalg.svd(P @ np.linalg.cholesky(C22 + 1e-9 * np.eye(D)), full_matrices=False)
        P = (U[:, :rank] * S[:rank]) @ Vt[:rank] @ np.linalg.inv(np.linalg.cholesky(C22 + 1e-9 * np.eye(D)))
    return P


def measure(R, U1, U2, e1):
    return dict(shared_left=r2(R, e1), unique_kept=r2(U1, e1), other_in=r2(U2, e1))


def theory(mats, rho1=0.0, rho2=0.0, noise2=0.0, obsR2=1.0):
    """population quantities: Cov of (R, U1, U2, e1) in closed form; R^2 of each factor from e1 (linear, population)."""
    A1, B1, A2, B2 = mats
    k = int(round(obsR2 * dR))
    S = np.eye(dR + 2 * dU)                                        # Cov(R, U1, U2)
    S[:dR, dR:dR + dU] = S[dR:dR + dU, :dR] = rho1 * np.eye(dR)
    S[:dR, dR + dU:] = S[dR + dU:, :dR] = rho2 * np.eye(dR)
    # U1 = sqrt(1-rho1^2) Z1 + rho1 R -> Var(U1) = 1 per coordinate, Cov(R, U1) = rho1 I  (as sampled)
    M1 = np.hstack([A1, B1, np.zeros((D, dU))])                    # h1 = M1 [R; U1; U2]
    A2v = A2.copy(); A2v[:, k:] = 0
    M2 = np.hstack([A2v, np.zeros((D, dU)), B2])
    C11, C22, C12 = M1 @ S @ M1.T, M2 @ S @ M2.T + noise2 ** 2 * np.eye(D), M1 @ S @ M2.T
    P = C12 @ np.linalg.pinv(C22)
    E = M1 - P @ M2                                                # e1 = E [R; U1; U2] - P n2
    Cee = E @ S @ E.T + noise2 ** 2 * P @ P.T
    out = {}
    for name, sl in (("shared_left", slice(0, dR)), ("unique_kept", slice(dR, dR + dU)), ("other_in", slice(dR + dU, dR + 2 * dU))):
        Cfe = S[sl] @ E.T                                          # Cov(factor, e1)
        expl = np.trace(Cfe @ np.linalg.pinv(Cee) @ Cfe.T)
        out[name] = float(expl / np.trace(S[sl, sl]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); ap.add_argument("--n", type=int, default=20000); a = ap.parse_args()
    mats = (rng.normal(size=(D, dR)), rng.normal(size=(D, dU)), rng.normal(size=(D, dR)), rng.normal(size=(D, dU)))
    res = {}

    def run(name, kw_s, kw_t=None, ridge=1e-6, rank=None, nfit=None, s_apply=None):
        R, U1, U2, h1, h2 = sample(a.n, mats=mats, **kw_s)
        P = fit_P(h1[:nfit] if nfit else h1, h2[:nfit] if nfit else h2, ridge, rank)
        if s_apply is not None:                                    # preference shift: fit at s1 = 1, apply at s1 = s_apply
            R, U1, U2, h1, h2 = sample(a.n, mats=mats, **{**kw_s, "s1": s_apply})
        e1 = h1 - (h2 - h2.mean(0)) @ P.T - h1.mean(0)
        res[name] = dict(measured=measure(R, U1, U2, e1), theory=theory(mats, **(kw_t if kw_t is not None else kw_s)) if s_apply is None and rank is None and nfit is None else None)
        m_ = res[name]["measured"]
        print(f"  {name:38s} shared_left {m_['shared_left']:.3f}  unique_kept {m_['unique_kept']:.3f}  other_in {m_['other_in']:.3f}"
              + (f"   theory {res[name]['theory']['shared_left']:.3f} / {res[name]['theory']['unique_kept']:.3f} / {res[name]['theory']['other_in']:.3f}" if res[name]["theory"] else ""))
    run("1 ideal", {})
    run("2a imperfect: noise in h2 (sd 1)", dict(noise2=1.0))
    run("2b imperfect: half of R unobserved in h2", dict(obsR2=0.5))
    run("3a correlated: Corr(R, U1) = 0.5", dict(rho1=0.5))
    run("3b correlated: Corr(R, U2) = 0.5", dict(rho2=0.5))
    run("4 capacity: rank-2 predictor (dim R = 4)", {}, rank=2)
    run("5a overfit: OLS on 40 samples", {}, nfit=40, ridge=1e-9)
    run("5b overfit control: ridge 1.0 on 40 samples", {}, nfit=40, ridge=1.0)
    run("6a preference: fit at s=1, apply at s=2", {}, s_apply=2.0)
    run("6b preference: fit at s=1, apply at s=0.3", {}, s_apply=0.3)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
