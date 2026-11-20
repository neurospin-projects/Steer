#!/usr/bin/env python3
"""Does the preference organise information under a CAPACITY CONSTRAINT?

Follow-up to encoder_information_probe.py, which found that at full width every
generative factor stays fully accessible from the frozen 512-d encoder output at
every preference (97.6-100% top-1, range <= 0.003). That rules out information
PRESERVATION as the mechanism but says nothing about information ORGANISATION:
lambda could still decide which directions of h carry which factor, and that only
shows up once the representation is squeezed.

So the same frozen h is projected to D in {4..512} with a basis that CANNOT
depend on the preference, and the factor probes are rerun at every D.

    PCA    one basis per (arm, seed, encoder), fitted on the TRAINING
           representations POOLED OVER ALL 15 PREFERENCES. Pooling is what makes
           it preference-independent: a per-preference basis would rotate with
           lambda and reintroduce exactly the adaptive read-out this experiment
           removes. The pooled mean is the centring point.
    random one fixed Gaussian matrix per D, drawn once from a global seed and
           reused for every arm, seed, encoder and preference. It is the control
           for "any D-dim squeeze would show this".

STEER's `dim` read-out, its sqrt(lambda) scaling and its block concatenation are
all absent. The only thing that varies across the 15 points is the encoder mix.

ADAPTATION-MAGNITUDE CONFOUND. `LoRADualLayer.forward_mix` applies unnormalised
coefficients, so modality m's total COEFFICIENT mass is lam_R + lam_U{m} =
1 - lam_U{other}. That is the confound found at full width. Coefficient mass is
not the same thing as the actual weight change: dW(lam) = (alpha/r)(w_R A_R B_R +
w_U A_U B_U), whose Frobenius norm also depends on the two branches' own norms
and on the angle between them. This script therefore measures ||dW(lam)||_F
directly and, at each constant coefficient mass, compares the preferences that
differ only in the shared-unique ratio -- the one contrast that separates "how
much adapter" from "which adapter".

Nothing is retrained; checkpoints are read-only; output goes to a dated dir.

Usage:
    python3 pareto_ssl/ablations/encoder_capacity_probe.py \
        --out Output_local/reprobe_20261118_capacity
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "pareto_ssl"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pareto_ssl.benchmark import simplex_grid, _abl_mix                    # noqa: E402
from encoder_information_probe import (ARMS, SEEDS, C_GRID, load_images,   # noqa: E402
                                       conv_feats, load_run, probe_block,
                                       entropy_bits)

DIMS = (4, 8, 16, 32, 64, 128, 256, 512)
RAND_SEED = 0          # the random control is FIXED: same matrix everywhere


@torch.no_grad()
def enc_outputs(pt, f1, f2, enc1, enc2, enc_cond, bs=8192):
    """h1(lam), h2(lam) only -- no heads, no blocks, no read-out."""
    m1r, m1u = _abl_mix(pt[0], pt[1])
    m2r, m2u = _abl_mix(pt[0], pt[2])
    H1, H2 = [], []
    for i in range(0, f1.shape[0], bs):
        a, b_ = f1[i:i + bs], f2[i:i + bs]
        H1.append(enc1.head_mix_from_feat(a, m1r, m1u) if enc_cond else a)
        H2.append(enc2.head_mix_from_feat(b_, m2r, m2u) if enc_cond else b_)
    return torch.cat(H1), torch.cat(H2)


@torch.no_grad()
def pooled_pca(train_reps, enc_idx, device):
    """Basis fitted on train features POOLED over the 15 preferences.

    Returns (mean, V) with V (512, 512), columns ordered by descending variance.
    Built from the pooled covariance rather than a full SVD of the 150k x 512
    stack: identical eigenvectors, 512x512 instead.
    """
    X = torch.cat([r[enc_idx] for r in train_reps]).to(torch.float64)
    mu = X.mean(0, keepdim=True)
    Xc = X - mu
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    evals, V = torch.linalg.eigh(cov)                 # ascending
    order = torch.argsort(evals, descending=True)
    return mu.to(torch.float32), V[:, order].to(torch.float32), evals[order].cpu().numpy()


@torch.no_grad()
def lora_norms(enc, grid, which_u):
    """||dW(lam)||_F for every preference, plus the two branches on their own.

    which_u: 1 for modality 1 (coefficient lam_U1), 2 for modality 2 (lam_U2).
    Returns None for a plain (lambda-blind) encoder, which has no adapter.
    """
    cl = getattr(enc, "classifier", None)
    if not hasattr(cl, "A_r"):
        return None
    s = cl.scale
    dR = (cl.A_r @ cl.B_r).double()
    dU = (cl.A_u @ cl.B_u).double()
    W = cl.linear.weight.double()
    nR, nU, nW = [float(x.norm()) for x in (dR, dU, W)]
    cos = float((dR * dU).sum() / max(nR * nU, 1e-12))
    out = {"W_fro": nW, "dW_R_fro": s * nR, "dW_U_fro": s * nU,
           "cos_R_U": cos, "scale": float(s), "per_lambda": []}
    for p in grid:
        w_r, w_u = _abl_mix(p[0], p[which_u])
        n = float((s * (w_r * dR + w_u * dU)).norm())
        out["per_lambda"].append({
            "lam": list(p), "coef_mass": float(w_r + w_u),
            "dW_fro": n, "dW_over_W": n / nW})
    return out


def run_one(arm, seed, part, images, device, grid, out_dir, rand_mats,
            bases_wanted=("pca", "rand"), scale="perdim"):
    t0 = time.time()
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(part, device)

    reps, labs = {}, {}
    for split in ("train", "val", "test"):
        X1, X2, yr, y1, y2 = images[split]
        f1, f2 = conv_feats(enc1, enc2, X1, X2, enc_cond)
        reps[split] = [enc_outputs(p, f1, f2, enc1, enc2, enc_cond) for p in grid]
        labs[split] = {"share": yr, "unique1": y1, "unique2": y2}
    n_class = int(max(labs["train"][k].max() for k in labs["train"])) + 1

    bases = {}
    for ei in (0, 1):
        mu, V, ev = pooled_pca(reps["train"], ei, device)
        bases[ei] = (mu, V, ev)

    onehot = {s: F.one_hot(torch.as_tensor(labs[s]["share"], device=device).long(),
                           n_class).float() for s in reps}
    # (measure, encoder index, target task, condition on R?)
    SPECS = [("h1__share", 0, "share", False), ("h2__share", 1, "share", False),
             ("h1__unique1", 0, "unique1", False), ("h2__unique2", 1, "unique2", False),
             ("h1_R__unique1", 0, "unique1", True), ("h2_R__unique2", 1, "unique2", True)]

    rows = []
    for D in DIMS:
        for basis in bases_wanted:
            proj = {}
            for ei in (0, 1):
                mu, V, _ = bases[ei]
                P = V[:, :D] if basis == "pca" else rand_mats[D]
                c = mu if basis == "pca" else 0.0
                proj[ei] = {s: torch.stack([(r[ei] - c) @ P for r in reps[s]])
                            for s in ("train", "val", "test")}
            for name, ei, task, cond in SPECS:
                X = {}
                for s in ("train", "val", "test"):
                    st = proj[ei][s]
                    if cond:
                        st = torch.cat(
                            [st, onehot[s].unsqueeze(0).expand(len(grid), -1, -1)], -1)
                    X[s] = st
                y = {s: labs[s][task] for s in ("train", "val", "test")}
                acc, ce, cs = probe_block(X, y, n_class, device, scale=scale)
                H = entropy_bits(y["test"], n_class)
                for li, p in enumerate(grid):
                    rows.append({
                        "arm": arm, "seed": seed, "D": D, "basis": basis, "scale": scale,
                        "measure": name, "target": task,
                        "lam_R": p[0], "lam_U1": p[1], "lam_U2": p[2],
                        "coef_mass": p[0] + (p[1] if ei == 0 else p[2]),
                        "test_acc": float(acc[li]), "test_ce_bits": float(ce[li]),
                        "H_bits": H, "mi_lb_bits": float(max(0.0, H - ce[li])),
                        "best_C": float(cs[li])})

    rec = {"arm": arm, "seed": seed, "enc_conditioned": enc_cond,
           "ablation": tm.get("ablation"), "dims": list(DIMS), "c_grid": list(C_GRID),
           "n_class": n_class, "scale": scale,
           "bases": list(bases_wanted),
           "pca_explained_var_ratio": {
               str(d): float(bases[0][2][:d].sum() / bases[0][2].sum()) for d in DIMS},
           "lora": {"m1": lora_norms(enc1, grid, 1), "m2": lora_norms(enc2, grid, 2)},
           "seconds": round(time.time() - t0, 1), "rows": rows}
    with open(os.path.join(out_dir, f"{arm}_s{seed}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    l1 = rec["lora"]["m1"]
    print(f"[{arm} s{seed}] enc_cond={enc_cond} "
          f"pca64={rec['pca_explained_var_ratio']['64']:.3f} "
          + (f"dW_R/W={l1['dW_R_fro']/l1['W_fro']:.3f} "
             f"dW_U/W={l1['dW_U_fro']/l1['W_fro']:.3f} cos={l1['cos_R_U']:+.3f} "
             if l1 else "no-adapter ")
          + f"{rec['seconds']}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--data", default="CoMM/data/tri15_corr00",
                    help="tri15_corr00 (2800 records) is the set the benchmark "
                         "actually reads and the set these checkpoints were "
                         "trained on. trifeatures_15shapes_corr00 (50000) has the "
                         "SAME filenames but different images and labels.")
    ap.add_argument("--out", default="Output_local/reprobe_20261118_capacity")
    ap.add_argument("--bases", default="pca,rand")
    ap.add_argument("--scale", default="perdim", choices=("perdim", "global"),
                    help="per-coordinate z-score, or one scalar (keeps the "
                         "PCA variance ordering instead of whitening)")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = simplex_grid(5)
    torch.manual_seed(0)

    g = torch.Generator(device="cpu").manual_seed(RAND_SEED)
    base = torch.randn(512, max(DIMS), generator=g)
    # nested: the D-dim control is the first D columns of one draw, so the random
    # curve is monotone in D by construction, like the PCA one.
    rand_mats = {d: (base[:, :d] / d ** 0.5).to(device) for d in DIMS}

    images = {}
    for split in ("train", "val", "test"):
        t = time.time()
        images[split] = load_images(a.data, split, device)
        print(f"[images] {split}: {images[split][0].shape[0]} pairs "
              f"in {time.time() - t:.0f}s", flush=True)

    all_rows = []
    for arm in a.arms.split(","):
        for seed in [int(s) for s in a.seeds.split(",")]:
            part = os.path.join(a.parts, f"{arm}_s{seed}",
                                "simclr_simplex_enc_decomp_R")
            if not os.path.isdir(part):
                print(f"[skip] {part}", flush=True); continue
            all_rows += run_one(arm, seed, part, images, device, grid, a.out,
                                rand_mats, tuple(a.bases.split(",")), a.scale)

    if all_rows:
        with open(os.path.join(a.out, "capacity_measures.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
        print(f"wrote {len(all_rows)} rows -> {a.out}/capacity_measures.csv")


if __name__ == "__main__":
    main()
