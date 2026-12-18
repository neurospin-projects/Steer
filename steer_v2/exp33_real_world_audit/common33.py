"""Experiment 33 -- shared helpers: checkpoint registry, loading, encoder forward with exact adapter ablations, hooks.

Every checkpoint (STEER V1 and STEER V2) is in the V1 probe layout (enc_v.pth, enc_t.pth, proj_{v,t}_{r,u}.pth,
train_meta.json), so ONE loader serves both: pareto_ssl.multibench.probe._load_models. Nothing in the V1 tree is edited.

Encoder conditioning (V1 LoRADualLayer.forward_mix):  dW = scale * (w_r * A_r B_r + w_u * A_u B_u)   -- linear in the
coefficients, so the adapter ablations below are EXACT and keep the remaining coefficient unchanged (no renormalisation):
    full    (w_r, w_u)        r_only (w_r, 0)        u_only (0, w_u)        off (0, 0)
Modality ordering (V1 and V2 identical, verified in EXP33_report_phase1): M1 = enc_v ("vision" slot; AV-MNIST: image),
M2 = enc_t ("text" slot; AV-MNIST: audio).  enc_v.forward_mix(x, lam_R, lam_U1), enc_t.forward_mix(x, lam_R, lam_U2).
"""
import contextlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

V1_ROOT_SNAPSHOT = os.environ.get("STEER_V1_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, V1_ROOT_SNAPSHOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pareto_ssl.multibench.probe as P                                   # noqa: E402
from pareto_ssl.networks import LoRADualLayer                             # noqa: E402
from registry33 import SEEDS_V1, SEEDS_V2, registry                        # noqa: E402,F401

FILM = "simplex_enc_decomp_R"
GRID15 = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
GRID15 = sorted(GRID15, key=lambda l: (l[0], l[1]))
CENTROID = (1 / 3, 1 / 3, 1 / 3)
VERTICES = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0)}
MIXED = {"R-heavy": (0.5, 0.25, 0.25), "U1-heavy": (0.25, 0.5, 0.25), "U2-heavy": (0.25, 0.25, 0.5)}
ABLATIONS = ("full", "r_only", "u_only", "off")
DATASETS = ("mosei", "mosei_multitask", "humor", "avmnist")
def dense_grid(side=8):
    return [(i / side, j / side, (side - i - j) / side) for i in range(side + 1) for j in range(side + 1 - i)]


def load(d, ds, device):
    """-> dict(enc_v, enc_t, heads=(pvr, ptr, pvu, ptu), cond=bool, meta). Uses probe.py's own loader."""
    P.reset_readout_state()
    meta = json.load(open(os.path.join(d, "train_meta.json")))
    enc_v, enc_t, pvr, ptr, pvu, ptu = P._load_models(d, 5, ds, 40, 64, device, None, None, FILM)
    for m in (enc_v, enc_t, pvr, ptr, pvu, ptu):
        m.eval()
    cond = bool(P._SIMPLEX_ENC[0]) and hasattr(enc_v, "forward_mix") and getattr(enc_v, "lora", True)
    return dict(enc_v=enc_v, enc_t=enc_t, heads=(pvr, ptr, pvu, ptu), cond=cond, meta=meta)


def pin(M):
    """the preference a pinned (matched-capacity) model was trained at: Exp31 fixedC = centroid, Exp34 specialists = their vertex"""
    fl = (M["meta"].get("steer_v2") or {}).get("fixed_lam")
    return tuple(float(x) for x in fl) if fl else CENTROID


def coeffs(lam, ablation):
    """(vision (w_r, w_u1), text (w_r, w_u2)) for an ablation, coefficients never renormalised."""
    r, u1, u2 = lam
    if ablation == "full":
        return (r, u1), (r, u2)
    if ablation == "r_only":
        return (r, 0.0), (r, 0.0)
    if ablation == "u_only":
        return (0.0, u1), (0.0, u2)
    if ablation == "off":
        return (0.0, 0.0), (0.0, 0.0)
    raise ValueError(ablation)


def enc_fwd(e, x, wr, wu, cond):
    return e.forward_mix(x, wr, wu) if cond else e(x)


@torch.no_grad()
def extract(M, ds, split, lam, device, ablation="full", bs=64, max_n=None):
    """encoder outputs (h_v, h_t, y) at encoder preference lam. bs=64: MOSEI pads to the in-batch max length, and the
    stored V1 curves were produced at 64 (see project memory)."""
    (vr, vu), (tr, tu) = coeffs(lam, ablation)
    hv, ht, ys, n = [], [], [], 0
    for item in P._raw_batches(ds, split, bs):
        X, y = ((item[0], item[1]), item[2]) if len(item) == 3 else item
        v, t = X[0].float().to(device), X[1].float().to(device)
        hv.append(enc_fwd(M["enc_v"], v, vr, vu, M["cond"]).cpu()); ht.append(enc_fwd(M["enc_t"], t, tr, tu, M["cond"]).cpu())
        ys.append(y.numpy().reshape(-1) if isinstance(y, torch.Tensor) else np.asarray(y).reshape(-1))
        n += len(v)
        if max_n and n >= max_n:
            break
    return torch.cat(hv), torch.cat(ht), np.concatenate(ys)


@torch.no_grad()
def blocks(M, h_v, h_t, device, chunk=1024):
    """every representation component, exactly as probe.py builds them for decomp_R (heads are lambda-free)."""
    pvr, ptr, pvu, ptu = M["heads"]
    out = {k: [] for k in ("r1", "r2", "R", "u1", "u2")}
    for i in range(0, len(h_v), chunk):
        hv, ht = h_v[i:i + chunk].to(device), h_t[i:i + chunk].to(device)
        rv, rt = pvr(hv), ptr(ht)
        out["r1"].append(rv.cpu()); out["r2"].append(rt.cpu())
        out["R"].append(F.normalize((rv + rt) / 2.0, dim=-1).cpu())
        out["u1"].append(pvu(hv).cpu()); out["u2"].append(ptu(ht).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def components(h_v, h_t, B):
    """the probe inputs of section 11 (numpy). 'fused_fixed' is bit-identical to probe.py --readout none."""
    n = lambda *xs: F.normalize(torch.cat(xs, dim=-1), dim=-1).numpy()   # noqa: E731
    return {"raw_M1": h_v.numpy(), "raw_M2": h_t.numpy(), "h1+h2": n(h_v, h_t), "r1": B["r1"].numpy(), "r2": B["r2"].numpy(),
            "R_fused": B["R"].numpy(), "u1": B["u1"].numpy(), "u2": B["u2"].numpy(),
            "R+u1": n(B["R"], B["u1"]), "R+u2": n(B["R"], B["u2"]), "u1+u2": n(B["u1"], B["u2"]),
            "R+r1": n(B["R"], B["r1"]), "R+r2": n(B["R"], B["r2"]),          # Exp35 matched-dimension controls for R+u1 / R+u2
            "fused_fixed": n(B["R"], B["u1"], B["u2"])}


def adaptive(B, lam):
    """probe.py --readout dim (largest-remainder allocation of 64 dims by lambda, leading coordinates), reproduced on the
    same blocks; verified against probe.py's own function in self_test()."""
    D = B["R"].shape[-1]
    raw = [lam[0] * D, lam[1] * D, lam[2] * D]
    base = [int(x) for x in raw]
    for i in sorted(range(3), key=lambda i: raw[i] - base[i], reverse=True)[:D - sum(base)]:
        base[i] += 1
    parts = [Bk[:, :nb] for Bk, nb in zip((B["R"], B["u1"], B["u2"]), base) if nb > 0]
    return F.normalize(torch.cat(parts, dim=-1), dim=-1).numpy()


def self_test(M, ds, device):
    """the harness must reproduce probe.py's own read-outs on real features before anything else is computed."""
    h_v, h_t, _ = extract(M, ds, "valid", (0.25, 0.5, 0.25), device, max_n=512)
    B = blocks(M, h_v, h_t, device)
    if M["cond"]:      # the recording patch must reach the encoder's own LoRA class, or section 13 would be silently empty
        with recording() as rows:
            extract(M, ds, "valid", (0.25, 0.5, 0.25), device, max_n=64)
        assert rows, "LoRADualLayer patch did not reach the loaded encoder (different class object)"
        h2, _, _ = extract(M, ds, "valid", (0.25, 0.5, 0.25), device, max_n=512)
        assert float((h2 - h_v).abs().max()) < 1e-5, "recording forward changed the encoder output"
    pvr, ptr, pvu, ptu = M["heads"]
    errs = {}
    for ro, lam in (("none", (0.25, 0.5, 0.25)), ("dim", (0.25, 0.5, 0.25)), ("dim", (0.0, 0.25, 0.75))):
        P._READOUT[0] = ro
        try:
            ref = P._apply_heads(h_v, h_t, pvr, pvu, ptr, ptu, lam=lam, device=device, modality="both", film_mode=FILM)
        finally:
            P._READOUT[0] = "amp"
        mine = components(h_v, h_t, B)["fused_fixed"] if ro == "none" else adaptive(B, lam)
        errs[f"{ro}@{lam}"] = float(np.abs(ref - mine).max())
    assert max(errs.values()) < 1e-5, f"read-out reproduction failed: {errs}"
    return errs


# ---------------------------------------------------------------- adapter functional influence (section 13)
_REC = {"on": False, "rows": None}
_orig_mix = LoRADualLayer.forward_mix


def _rec_mix(self, h, w_r, w_u):
    if not _REC["on"]:
        return _orig_mix(self, h, w_r, w_u)
    dW = self.scale * (w_r * (self.A_r @ self.B_r) + w_u * (self.A_u @ self.B_u))
    base = F.linear(h, self.linear.weight, self.linear.bias)
    delta = F.linear(h, dW)
    dr = F.linear(h, self.scale * w_r * (self.A_r @ self.B_r)); du = F.linear(h, self.scale * w_u * (self.A_u @ self.B_u))
    _REC["rows"].setdefault(id(self), []).append(dict(
        base=float(base.norm(dim=-1).mean()), delta=float(delta.norm(dim=-1).mean()),
        delta_r=float(dr.norm(dim=-1).mean()), delta_u=float(du.norm(dim=-1).mean()),
        rel=float((delta.norm(dim=-1) / base.norm(dim=-1).clamp_min(1e-8)).mean())))
    return base + delta


LoRADualLayer.forward_mix = _rec_mix


@contextlib.contextmanager
def recording():
    _REC["on"], _REC["rows"] = True, {}
    try:
        yield _REC["rows"]
    finally:
        _REC["on"] = False


def lora_layers(e):
    """[(name, LoRADualLayer)] in forward order."""
    return [(n, m) for n, m in e.named_modules() if isinstance(m, LoRADualLayer)]


def weight_stats(e):
    rows = []
    for n, m in lora_layers(e):
        W = m.linear.weight.detach()
        dR, dU = m.scale * (m.A_r @ m.B_r).detach(), m.scale * (m.A_u @ m.B_u).detach()
        rows.append(dict(layer=n, rank=int(m.A_r.shape[1]), scale=float(m.scale), W=float(W.norm()),
                         dW_R=float(dR.norm()), dW_U=float(dU.norm()), ratio_R=float(dR.norm() / W.norm()),
                         ratio_U=float(dU.norm() / W.norm()),
                         cos_R_U=float((dR.flatten() @ dU.flatten()) / (dR.norm() * dU.norm()).clamp_min(1e-12))))
    return rows


# ---------------------------------------------------------------- representation geometry (section 10)
def lin_cka(X, Y):
    X = X - X.mean(0, keepdims=True); Y = Y - Y.mean(0, keepdims=True)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def erank(X):
    s = np.linalg.svd(X - X.mean(0, keepdims=True), compute_uv=False)
    p = s / (s.sum() + 1e-12)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum())), (s[:16] / (s[0] + 1e-12)).round(4).tolist()


def knn_overlap(X, Y, k=10):
    def nn(Z):
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        S = Z @ Z.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    a, b = nn(X), nn(Y)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def pair_stats(X, Y):
    """same samples, two preferences: CKA, mean cosine, normalised distance, pairwise-distance correlation, kNN overlap."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    if X.shape[1] == Y.shape[1]:
        cos = float((Xn * Yn).sum(1).mean())
        nd = float(np.linalg.norm(X - Y, axis=1).mean() / (np.linalg.norm(X, axis=1).mean() + 1e-12))
    else:
        cos = nd = None
    dX, dY = 1 - Xn @ Xn.T, 1 - Yn @ Yn.T
    iu = np.triu_indices(len(X), 1)
    return dict(cka=lin_cka(X, Y), cos=cos, norm_dist=nd, dist_corr=float(np.corrcoef(dX[iu], dY[iu])[0, 1]),
                knn10=knn_overlap(X, Y))
