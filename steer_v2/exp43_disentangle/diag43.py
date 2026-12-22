"""Exp43 representation diagnostics on a fixed validation set (no labels): every head's health, dependence between the
shared and unique heads (nHSIC with the median-heuristic bandwidth of the data at hand, raw HSIC, linear CKA, shuffled-pair
control), kernel statistics and retrieval. Deterministic: seeded augmentation, no parameter or RNG side effect."""
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp08_steer_preference"))
from common import trunk, head, mix          # noqa: E402
import tb43 as T                              # noqa: E402

HEADS = ("r1", "r2", "u1", "u2")
PAIRS = {"u1_r2": ("u1", "r2"), "u2_r1": ("u2", "r1"), "u1_r1": ("u1", "r1"), "u2_r2": ("u2", "r2"), "r1_r2": ("r1", "r2")}


@torch.no_grad()
def represent(m, ds, device, lam, batch=100):
    """Two augmented views (seeded) of every record: h, r, u (normalised) and the heads' pre-normalisation outputs."""
    rs = torch.get_rng_state(); cs = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(0)
    (a, b), (c, d) = mix(lam)
    out = {}
    for views in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4):
        for v, s in ((0, "a"), (1, "b")):
            h1 = head(m["enc_m1"], trunk(m["enc_m1"], views[0][v].to(device)), a, b)
            h2 = head(m["enc_m2"], trunk(m["enc_m2"], views[1][v].to(device)), c, d)
            row = {"h1": h1, "h2": h2}
            for k, hk in (("r1", h1), ("u1", h1), ("r2", h2), ("u2", h2)):
                p = m[f"proj_{k}"]
                row[k + "_pre"] = p.net(hk)
                row[k] = p(hk)
            for k, x in row.items():
                out.setdefault(f"{k}_{s}", []).append(x.float())
    torch.set_rng_state(rs)
    if cs is not None:
        torch.cuda.set_rng_state_all(cs)
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def rep_diagnostics(R, sig=None, n_shuffle=5, gen_seed=4343):
    """Scalars (dict) + singular spectra. sig: fixed bandwidths {head: sigma} (Stage B training kernels); None = median heuristic."""
    sc, spectra = {}, {}
    for k in HEADS:
        hst, s = T.health(R[f"{k}_pre_a"], R[f"{k}_a"], R[f"{k}_b"])
        sc.update({f"health_{k}/{n}": v for n, v in hst.items()})
        spectra[k] = s
    g = torch.Generator(device="cpu").manual_seed(gen_seed)
    for name, (x, y) in PAIRS.items():
        X, Y = R[f"{x}_a"], R[f"{y}_a"]
        sx, sy = (sig[x], sig[y]) if sig else (T.median_sigma(X), T.median_sigma(Y))
        raw, nh, st = T.hsic_terms(X, Y, sx, sy)
        sc[f"dependence/nHSIC_{name}"], sc[f"dependence/HSIC_{name}"] = float(nh), float(raw)
        sc[f"dependence/linCKA_{name}"] = T.linear_cka(X, Y)
        sh = [float(T.nhsic(X, Y[torch.randperm(len(Y), generator=g).to(Y.device)], sx, sy)) for _ in range(n_shuffle)]
        sc[f"dependence/nHSIC_shuffled_{name}"] = sum(sh) / len(sh)
        if name in ("u1_r2", "u2_r1"):
            sc.update({f"kernel_{name}/{k_}": float(v) for k_, v in st.items()})
    sc["retrieval/cross_modal_r1_to_r2"] = T.top1(R["r1_a"], R["r2_a"])
    sc["retrieval/cross_modal_r2_to_r1"] = T.top1(R["r2_a"], R["r1_a"])
    for k in HEADS:
        sc[f"retrieval/unimodal_{k}_a_to_b"] = T.top1(R[f"{k}_a"], R[f"{k}_b"])
    return sc, spectra
