#!/usr/bin/env python3
"""Encoder-level factor probing across the 2-simplex (ICLR reviewer response).

    "whether the preference coordinates control the intended shared and
     modality-specific information. The PID analysis concerns downstream
     predictions, while accuracy changes with a fixed readout show that encoder
     conditioning affects performance but do not directly establish the intended
     information-level behavior."

The quantity under test is h, the FROZEN ENCODER OUTPUT:

    h1(lam) = normalize(classifier_mix(conv(x1), w_R, w_U1))      512-d
    h2(lam) = normalize(classifier_mix(conv(x2), w_R, w_U2))      512-d

taken BEFORE the projection heads, with NO dimension allocation, NO block
concatenation and NO sqrt(lam) block scaling. The mix coefficients are routed
exactly as benchmark.py:_extract routes them at probe time -- each modality sees
(lam_R, its own lam_U) through _abl_mix -- so the representation scored here is
one the model was actually fit on. For the lambda-blind arms (decomp_R_sites ==
[]) the checkpoint is a plain AlexNetEncoder and h carries no lam argument at
all, so h is bit-identical across the 15 preferences by construction; the
invariance is still measured rather than asserted (max|dh| is reported).

Nothing is retrained. Checkpoints are opened read-only and every output goes to
a fresh dated directory.

Measurements, per (arm, seed, preference):

  encoder level (the main analysis, section 2/4/5)
      {Shape, Deformation, Texture} x {h1, h2}          6 probes
  conditional (section 3)
      Deformation from [h1 ; onehot(Shape)]             2 probes
      Texture     from [h2 ; onehot(Shape)]
  projection heads (section 6, reported separately)
      {Shape, Deformation, Texture} x {R, U1, U2}       9 probes

R/U1/U2 are assembled exactly as benchmark.py:_extract does -- R is the two
modalities' r-heads averaged then renormalised, U1/U2 are raw -- but stop before
the read-out.

Information: every probe also reports a variational LOWER BOUND on the mutual
information, I(h;Y) >= H(Y) - CE_test, with CE the held-out cross-entropy in
bits of the same linear model. This is a lower bound achieved by one particular
linear decoder, NOT mutual information and NOT a PID quantity; a larger value
means more LINEARLY DECODABLE information, and a smaller value does not prove
the information is absent. The conditional bound uses H(U|R) = H(U) because the
trifeature factors are sampled independently.

Pair construction is inherited verbatim from PairProbeDataset (same rng seed,
same max_pairs), so the rows here are the rows the reported Trifeature numbers
were computed on. Only the label tuple is widened: the pair is (record i -> M1,
record j -> M2) with R_i == R_j, so Deformation (U1 of record i) lives in M1 and
Texture (U2 of record j) lives in M2. Probing U1 from h2 and U2 from h1 is
therefore a genuine chance-level control, not a weak signal.

Usage:
    python3 pareto_ssl/ablations/encoder_information_probe.py \
        --parts pareto_ssl/results_ablation_mech/_parts \
        --data  data/trifeatures_15shapes_corr00 \
        --out   Output_local/reprobe_20261118_encoder_info
"""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "pareto_ssl"))

from pareto_ssl import datasets as D                                    # noqa: E402
from pareto_ssl.datasets import PairProbeDataset                        # noqa: E402
from pareto_ssl.networks import (AlexNetEncoder, LoRAAlexNetEncoder,    # noqa: E402
                                 ProjectionHead)
from pareto_ssl.benchmark import simplex_grid, set_ablation, _abl_mix   # noqa: E402

ARMS = ["neither", "loss_only", "lora_only", "full"]
NICE = {"neither": "Neither", "loss_only": "Loss-only",
        "lora_only": "LoRA-only", "full": "Full STEER"}
SEEDS = [42, 43, 44, 45, 46]
# task -> (generative factor, which modality carries it)
FACTORS = [("share", "Shape"), ("unique1", "Deformation"), ("unique2", "Texture")]
C_GRID = (1e-3, 1e-2, 0.1, 1.0, 10.0)
N_CLASSES = None   # read off the labels


# --------------------------------------------------------------------------
# data: the reported pairs, widened to carry all three factor labels at once
# --------------------------------------------------------------------------
class TriLabelPairs(PairProbeDataset):
    """PairProbeDataset with every label, not one.

    Subclassed rather than reimplemented so the pair list is *the same object*
    the reported numbers used: same rng seed, same max_pairs, same grouping.
    Only __getitem__ changes.
    """
    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        ri, rj = self.records[i], self.records[j]
        k1, k2 = D.pair_path_keys()
        u1_key, u2_key = D.pair_unique_keys()
        from PIL import Image
        m1 = D._EVAL(Image.open(D._remap(ri[k1], self.data_dir)).convert("RGB"))
        m2 = D._EVAL(Image.open(D._remap(rj[k2], self.data_dir)).convert("RGB"))
        return m1, m2, int(ri["R"]), int(ri[u1_key]), int(rj[u2_key])


def load_images(data_dir, split, device, batch_size=512, workers=8):
    """Decode one split ONCE and keep it resident.

    The 20 (arm, seed) runs all probe the same 14 670 pairs -- only the weights
    differ -- so decoding per run would pay the same 29 340 PNG reads twenty
    times over a networked filesystem. The transform is still PairProbeDataset's
    _EVAL, applied by the same DataLoader, so the tensors are bit-identical to
    what the per-run path produced; they are merely kept.
    """
    ds = TriLabelPairs(data_dir, split=split, task="share")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    X1, X2, YR, Y1, Y2 = [], [], [], [], []
    for m1, m2, yr, y1, y2 in dl:
        X1.append(m1.to(device)); X2.append(m2.to(device))
        YR.append(yr); Y1.append(y1); Y2.append(y2)
    return (torch.cat(X1), torch.cat(X2),
            torch.cat(YR).numpy(), torch.cat(Y1).numpy(), torch.cat(Y2).numpy())


@torch.no_grad()
def conv_feats(enc1, enc2, X1, X2, enc_cond, batch_size=512):
    """lambda-INDEPENDENT part of the forward pass, computed once per (run, split).

    enc_cond: the conv trunk of LoRAAlexNetEncoder carries no adapter, so feat()
    returns the 9216-d flattened trunk output and the (cheap) LoRA classifier is
    rerun per preference. A plain encoder has no such split, so its full 512-d
    output is already the final h and is returned as-is.
    """
    F1, F2 = [], []
    for i in range(0, X1.shape[0], batch_size):
        a, b_ = X1[i:i + batch_size], X2[i:i + batch_size]
        if enc_cond:
            F1.append(enc1.feat(a)); F2.append(enc2.feat(b_))
        else:
            F1.append(enc1(a)); F2.append(enc2(b_))
    return torch.cat(F1), torch.cat(F2)


# --------------------------------------------------------------------------
# probe: batched multinomial logistic regression on GPU
# --------------------------------------------------------------------------
def _fit_batched(Xtr, ytr, Xva, yva, Xte, yte, c_grid, n_class, n_prob,
                 steps=600, device="cuda", return_val=False):
    """Fit n_prob x |c_grid| independent softmax regressions in one pass.

    Problem p uses features Xtr[p]; the |c_grid| costs are stacked on top, so the
    weight tensor is (n_prob * |c_grid|, D, K) and the problems never interact --
    the loss is a plain sum of independent terms, so each block's gradient is its
    own. Objective matches sklearn's LogisticRegression:

        mean_i CE_i + ||W||^2 / (2 C N)

    Returns per-problem (test top-1, test CE in bits, chosen C), with C selected
    on the validation split and NO refit (the reported model is the one fit on
    train alone, as the protocol says).
    """
    nC = len(c_grid)
    K = n_prob * nC
    Dd = Xtr.shape[-1]
    N = Xtr.shape[1]
    # replicate each problem once per cost
    idx = torch.arange(n_prob, device=device).repeat_interleave(nC)
    Xtr_b, Xva_b, Xte_b = Xtr[idx], Xva[idx], Xte[idx]
    ytr_b = ytr[idx]
    lam = torch.tensor([1.0 / (2.0 * c * N) for _ in range(n_prob) for c in c_grid],
                       device=device).view(K, 1, 1)

    W = torch.zeros(K, Dd, n_class, device=device, requires_grad=True)
    b = torch.zeros(K, 1, n_class, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = torch.baddbmm(b, Xtr_b, W)                       # (K, N, n_class)
        ce = F.cross_entropy(logits.reshape(-1, n_class), ytr_b.reshape(-1),
                             reduction="none").view(K, N).mean(1)
        loss = (ce + (lam.view(K) * (W ** 2).sum((1, 2)))).sum()
        loss.backward()
        opt.step(); sched.step()

    with torch.no_grad():
        def _acc_ce(Xb, yb):
            lg = torch.baddbmm(b, Xb, W)
            acc = (lg.argmax(-1) == yb).float().mean(1)
            ce = F.cross_entropy(lg.reshape(-1, n_class), yb.reshape(-1),
                                 reduction="none").view(K, -1).mean(1)
            return acc, ce / math.log(2.0)                        # bits
        va_acc, _ = _acc_ce(Xva_b, yva[idx])
        te_acc, te_ce = _acc_ce(Xte_b, yte[idx])

    va_acc = va_acc.view(n_prob, nC); te_acc = te_acc.view(n_prob, nC)
    te_ce = te_ce.view(n_prob, nC)
    pick = va_acc.argmax(1)
    r = torch.arange(n_prob, device=device)
    out = (te_acc[r, pick].cpu().numpy(), te_ce[r, pick].cpu().numpy(),
           np.asarray([c_grid[i] for i in pick.cpu().numpy()]))
    # the validation accuracy of the SELECTED C, for picking a preference the
    # same way the protocol picks a hyper-parameter -- never on test
    return out + (va_acc[r, pick].cpu().numpy(),) if return_val else out


def _standardise(tr, va, te, mode="perdim"):
    """Centre on the train mean, then rescale.

    mode="perdim"  z-score each coordinate (sklearn's StandardScaler).
    mode="global"  divide every coordinate by ONE scalar, the train RMS.

    The mode matters for a PCA basis and only for a PCA basis: per-dimension
    z-scoring divides each principal component by its own standard deviation,
    i.e. it WHITENS. The variance ordering that makes "the top D PCs" meaningful
    is then thrown away, low-variance noise directions are amplified to the same
    scale as the leading ones, and accessibility stops being monotone in D. For a
    random basis the coordinates are already comparable, so the two modes agree.
    """
    mu = tr.mean(1, keepdim=True)
    if mode == "global":
        sd = (tr - mu).pow(2).mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    else:
        sd = tr.std(1, keepdim=True).clamp_min(1e-6)
    return (tr - mu) / sd, (va - mu) / sd, (te - mu) / sd


def probe_block(feats, labels, n_class, device, scale="perdim", return_val=False):
    """feats: dict split -> (n_prob, N, D) tensor. labels: dict split -> (N,)."""
    tr, va, te = _standardise(feats["train"], feats["val"], feats["test"], scale)
    n_prob = tr.shape[0]
    y = {s: torch.as_tensor(labels[s], device=device).long().unsqueeze(0).expand(n_prob, -1)
         for s in ("train", "val", "test")}
    return _fit_batched(tr, y["train"], va, y["val"], te, y["test"],
                        C_GRID, n_class, n_prob, device=device,
                        return_val=return_val)


def entropy_bits(y, n_class):
    p = np.bincount(np.asarray(y), minlength=n_class).astype(float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


# --------------------------------------------------------------------------
# one checkpoint
# --------------------------------------------------------------------------
def load_run(part, device, latent_dim=512, proj_dim=256, enc_alpha="meta"):
    """enc_alpha selects the adapter forward SCALE alpha/r.

    "meta"  -> train_meta's lora_alpha (8.0 here), i.e. scale 2.0: the strength
               the checkpoint was TRAINED at.
    None    -> scale 1.0, i.e. what benchmark.py:_load_enc actually builds at
               probe time, because it never forwards alpha. The reported
               Trifeature numbers were produced that way, so reproducing them
               bit-for-bit requires this setting.
    float   -> an explicit alpha.
    """
    tm = json.load(open(os.path.join(part, "train_meta.json")))
    sites = tm.get("decomp_R_sites")
    if sites is None:
        sites = ["proj"] if tm.get("decomp_R_proj") else ["enc"]
    enc_cond, head_cond = ("enc" in sites), ("proj" in sites)
    if head_cond:
        raise RuntimeError(f"{part}: head-conditioned checkpoints are not part of "
                           "the mechanism family this script analyses")
    set_ablation(tm.get("ablation", "full"))

    def _enc(name):
        _a = tm.get("lora_alpha") if enc_alpha == "meta" else enc_alpha
        e = (LoRAAlexNetEncoder(latent_dim, branches=tm.get("branches", 2),
                                rank=tm.get("lora_rank", 4), alpha=_a)
             if enc_cond else AlexNetEncoder(latent_dim)).to(device)
        e.load_state_dict(torch.load(os.path.join(part, name), map_location=device,
                                     weights_only=True))
        return e.eval()

    def _head(name):
        h = ProjectionHead(latent_dim, proj_dim).to(device)
        h.load_state_dict(torch.load(os.path.join(part, name), map_location=device,
                                     weights_only=True))
        return h.eval()

    return (_enc("lora_enc_0.pth"), _enc("lora_enc_1.pth"),
            _head("proj_m1_r.pth"), _head("proj_m2_r.pth"),
            _head("proj_m1_u.pth"), _head("proj_m2_u.pth"),
            enc_cond, tm)


def mix_coeffs(pt, normalize=False):
    """The (w_R, w_U) pair handed to each modality's LoRA layer at preference pt.

    Default (normalize=False) reproduces benchmark.py exactly: modality m gets
    the RAW (lam_R, lam_U{m}), whose sum is 1 - lam_U{other}, so lambda moves the
    branch ratio AND the total adapter mass at once.

    normalize=True rescales each modality's pair to sum to 1,

        bar_lam_R,m  = lam_R    / (lam_R + lam_U{m})
        bar_lam_U{m} = lam_U{m} / (lam_R + lam_U{m})

    so the mass is pinned at 1 everywhere and lambda carries DIRECTION only.
    This is an inference-time reparametrisation of the same frozen checkpoint:
    nothing is retrained, and the adapter is linear in its coefficients. The two
    preferences with a zero denominator -- (0,0,1) for modality 1 and (0,1,0)
    for modality 2 -- are undefined and must be excluded from the grid.
    """
    s1, s2 = pt[0] + pt[1], pt[0] + pt[2]
    if not normalize:
        return (pt[0], pt[1]), (pt[0], pt[2])
    if min(s1, s2) <= 0.0:
        raise ValueError(f"zero adapter mass at {pt}; exclude this preference")
    return (pt[0] / s1, pt[1] / s1), (pt[0] / s2, pt[2] / s2)


def norm_grid(grid):
    """The preferences on which the normalised mix is defined (drops 2 vertices)."""
    return [p for p in grid if (p[0] + p[1]) > 0.0 and (p[0] + p[2]) > 0.0]


@torch.no_grad()
def reps_at(pt, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, bs=4096,
            normalize=False):
    """(h1, h2, R, U1, U2) at one preference. Routing copied from benchmark.py."""
    (c1r, c1u), (c2r, c2u) = mix_coeffs(pt, normalize)
    m1r, m1u = _abl_mix(c1r, c1u)
    m2r, m2u = _abl_mix(c2r, c2u)
    H1, H2, RR, UU1, UU2 = [], [], [], [], []
    for i in range(0, f1.shape[0], bs):
        a, b_ = f1[i:i + bs], f2[i:i + bs]
        h1 = enc1.head_mix_from_feat(a, m1r, m1u) if enc_cond else a
        h2 = enc2.head_mix_from_feat(b_, m2r, m2u) if enc_cond else b_
        H1.append(h1); H2.append(h2)
        RR.append(F.normalize((pr1(h1) + pr2(h2)) / 2.0, dim=-1))
        UU1.append(pu1(h1)); UU2.append(pu2(h2))
    return tuple(torch.cat(v) for v in (H1, H2, RR, UU1, UU2))


def run_one(arm, seed, part, images, device, grid, out_dir, normalize=False):
    t0 = time.time()
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(part, device)

    feats, labs = {}, {}
    for split in ("train", "val", "test"):
        X1, X2, yr, y1, y2 = images[split]
        feats[split] = conv_feats(enc1, enc2, X1, X2, enc_cond)
        labs[split] = {"share": yr, "unique1": y1, "unique2": y2}
    n_class = int(max(labs["train"]["share"].max(), labs["train"]["unique1"].max(),
                      labs["train"]["unique2"].max())) + 1

    # representations at all 15 preferences, per split
    reps = {}
    for split in ("train", "val", "test"):
        f1, f2 = feats[split]
        reps[split] = [reps_at(p, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2, enc_cond,
                               normalize=normalize)
                       for p in grid]

    # measured lambda-invariance of h (asserted nowhere; the blind arms must be 0)
    def _spread(split, k):
        base = reps[split][0][k]
        return float(max((reps[split][i][k] - base).abs().max().item()
                         for i in range(1, len(grid))))
    inv = {"h1_max_abs_dev": _spread("test", 0), "h2_max_abs_dev": _spread("test", 1),
           "R_max_abs_dev": _spread("test", 2), "U1_max_abs_dev": _spread("test", 3),
           "U2_max_abs_dev": _spread("test", 4)}

    # Under normalisation h1 depends ONLY on lam_R/(lam_R+lam_U1), so every
    # preference sharing that ratio must give a bit-identical h1. Measured, not
    # asserted: a non-zero value here means the reparametrisation is not applied.
    if normalize:
        tie = {}
        for ei, key in ((0, "h1_ratio_tie_max_dev"), (1, "h2_ratio_tie_max_dev")):
            groups = defaultdict(list)
            for i, p in enumerate(grid):
                s_ = p[0] + p[1 + ei]
                groups[round(p[0] / s_, 9)].append(i)
            dev = 0.0
            for idxs in groups.values():
                for i in idxs[1:]:
                    dev = max(dev, float((reps["test"][i][ei]
                                          - reps["test"][idxs[0]][ei]).abs().max()))
            tie[key] = dev
        inv.update(tie)

    onehot = {s: F.one_hot(torch.as_tensor(labs[s]["share"], device=device).long(),
                           n_class).float() for s in reps}

    # (name, source index, target task, condition on R?)
    SPECS = (
        [(f"h1__{t}", 0, t, False) for t, _ in FACTORS] +
        [(f"h2__{t}", 1, t, False) for t, _ in FACTORS] +
        [("h1_R__unique1", 0, "unique1", True), ("h2_R__unique2", 1, "unique2", True)] +
        [(f"{blk}__{t}", bi, t, False)
         for blk, bi in (("R", 2), ("U1", 3), ("U2", 4)) for t, _ in FACTORS]
    )

    MIX = [mix_coeffs(p, normalize) for p in grid]
    rows = []
    for name, src, task, cond in SPECS:
        X = {}
        for s in ("train", "val", "test"):
            st = torch.stack([reps[s][i][src] for i in range(len(grid))])
            if cond:
                st = torch.cat([st, onehot[s].unsqueeze(0).expand(len(grid), -1, -1)], -1)
            X[s] = st
        y = {s: labs[s][task] for s in ("train", "val", "test")}
        acc, ce, cs = probe_block(X, y, n_class, device)
        H = entropy_bits(y["test"], n_class)
        for li, p in enumerate(grid):
            rows.append({
                "arm": arm, "seed": seed, "measure": name,
                "source": name.split("__")[0], "target": task,
                "lam_R": p[0], "lam_U1": p[1], "lam_U2": p[2],
                "mix1_R": MIX[li][0][0], "mix1_U": MIX[li][0][1],
                "mix2_R": MIX[li][1][0], "mix2_U": MIX[li][1][1],
                "test_acc": float(acc[li]), "test_ce_bits": float(ce[li]),
                "H_bits": H, "mi_lb_bits": float(max(0.0, H - ce[li])),
                "best_C": float(cs[li]),
            })

    rec = {"arm": arm, "seed": seed, "normalize_mix": bool(normalize),
           "ablation": tm.get("ablation"),
           "decomp_R_sites": tm.get("decomp_R_sites"), "enc_conditioned": enc_cond,
           "n_class": n_class, "n_train": int(len(labs["train"]["share"])),
           "n_val": int(len(labs["val"]["share"])), "n_test": int(len(labs["test"]["share"])),
           "c_grid": list(C_GRID), "lambda_invariance": inv,
           "seconds": round(time.time() - t0, 1), "rows": rows}
    with open(os.path.join(out_dir, f"{arm}_s{seed}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[{arm} s{seed}] enc_cond={enc_cond} "
          f"h-dev={inv['h1_max_abs_dev']:.2e} {rec['seconds']}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--data", default="CoMM/data/tri15_corr00",
                    help="tri15_corr00 (2800 records) is the set the benchmark "
                         "actually reads and the set these checkpoints were "
                         "trained on. trifeatures_15shapes_corr00 (50000) has the "
                         "SAME filenames but different images and labels.")
    ap.add_argument("--out", default="Output_local/reprobe_20261118_encoder_info")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--normalize-mix", action="store_true",
                    help="rescale each modality's (lam_R, lam_U) to sum to 1 at "
                         "inference time and drop the 2 undefined vertices")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = simplex_grid(5)
    if a.normalize_mix:
        full_n = len(grid)
        grid = norm_grid(grid)
        print(f"[normalize-mix] coefficients rescaled to sum to 1 per modality; "
              f"{full_n - len(grid)} vertices dropped, {len(grid)} preferences left",
              flush=True)
    torch.manual_seed(0)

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
                                normalize=a.normalize_mix)

    if all_rows:
        with open(os.path.join(a.out, "per_lambda_measures.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
        print(f"wrote {len(all_rows)} rows -> {a.out}/per_lambda_measures.csv")


if __name__ == "__main__":
    main()
