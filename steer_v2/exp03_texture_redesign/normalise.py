"""Remove low-level shortcuts from a raw texture field.

All targets are CANDIDATE-level (pooled over every class of one candidate, from a
separate calibration draw), never class-level, so they carry no label information.

    hist_match(f, q)         exact: the output's sorted values ARE the target quantiles
    radial_match(f, prof)    per radial frequency band, rescale |F| to the target
                             band amplitude; keeps phase and angular structure (A)
    amp_replace(f, prof)     |F| := isotropic target, keep phase (B): every image then
                             has the same power spectrum, up to the final hist step
Alternating spectrum and histogram steps (Heeger-Bergen style) and ending on the
histogram step makes the histogram exact and the spectrum approximately matched.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

N_Q = 1024
N_BANDS = 32


def quantiles(fields):
    return np.quantile(np.concatenate([f.ravel() for f in fields]), np.linspace(0, 1, N_Q))


def hist_match(f, q, mask=None, rng=None):
    out = f.copy()
    sel = np.ones(f.shape, bool) if mask is None else mask
    v = f[sel]
    # Ties (flat regions of a near-binary field) are broken by the local context
    # (a blurred copy), not by random noise, which would print as salt-and-pepper.
    tie = gaussian_filter(f, 3.0)[sel]
    tie = (tie - tie.min()) / max(np.ptp(tie), 1e-12) * 1e-6
    order = np.lexsort((tie, v))
    tgt = np.interp(np.linspace(0, 1, v.size), np.linspace(0, 1, q.size), q)
    w = np.empty_like(v)
    w[order] = tgt
    out[sel] = w
    return out


def _radius(n):
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    r = np.hypot(fx, fy)
    band = np.minimum((r / r.max() * N_BANDS).astype(int), N_BANDS - 1)
    return band


def radial_profile(f):
    F = np.abs(np.fft.fft2(f - f.mean()))
    b = _radius(f.shape[0])
    return np.array([F[b == k].mean() for k in range(N_BANDS)])


def radial_match(f, prof):
    F = np.fft.fft2(f - f.mean())
    b = _radius(f.shape[0])
    cur = np.array([np.abs(F[b == k]).mean() for k in range(N_BANDS)])
    gain = np.where(cur > 0, prof / np.maximum(cur, 1e-12), 0.0)
    gain[0] = 0.0
    return np.real(np.fft.ifft2(F * gain[b])) + f.mean()


def amp_replace(f, prof):
    F = np.fft.fft2(f - f.mean())
    b = _radius(f.shape[0])
    tgt = prof[b].copy()
    tgt[0, 0] = 0.0
    return np.real(np.fft.ifft2(tgt * np.exp(1j * np.angle(F)))) + f.mean()


SPECTRAL = {"A": radial_match, "B": amp_replace, "C": None}


def normalise(f, cand, targets, rng, n_iter=3):
    """Full-canvas normalisation; the in-mask histogram step is done by the caller."""
    spec = SPECTRAL[cand]
    if spec is not None:
        for _ in range(n_iter):
            f = hist_match(spec(f, targets["prof"]), targets["q"], rng=rng)
    return f
