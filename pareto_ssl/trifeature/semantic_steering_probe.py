#!/usr/bin/env python3
"""Does the ENCODER preference move the SEMANTICS, with the read-out removed?

WHY THIS EXISTS
---------------
A reviewer objected that the losses are surrogates, so nothing shows that raising
lambda_U1 actually raises the U1 information. Two earlier experiments cannot answer
that:

  * the mechanism ablation (results_ablation_mech) sweeps ONE lambda that drives the
    encoder mix and the `dim` read-out at the same time, so a lambda-blind encoder
    reproduces the whole curve;
  * crosslambda_probe.py separates the two axes but still scores through the `dim`
    read-out, which hands the probe round(lambda_b * d) dimensions of block b. Task R
    wins where it is given the most R dimensions -- near-tautological, and it says
    nothing about whether the block CONTENT changed.

Here the read-out is deleted outright. For every encoder preference the FULL
pre-read-out block is handed to the probe:

    Shape        <- R  = normalize((r1(h1) + r2(h2)) / 2)     (256-d, always)
    Deformation  <- U1 = u1(h1)                               (256-d, always)
    Texture      <- U2 = u2(h2)                               (256-d, always)

No dimension allocation, no truncation, no sqrt(lambda) amplitude, no PCA. The block
dimensionality is CONSTANT across the 15 preferences, so the only thing that varies is
the preference given to the encoder. Anything that moves must be the representation.

A FRESH probe is fitted independently at every preference (B._probe, the project's
standard protocol: StandardScaler, logistic regression, C chosen on a held-out fifth of
the TRAIN features, never the test split). Fresh probes matter because the blocks may
rotate across preferences -- we are asking whether the information is linearly
accessible, not whether one fixed classifier stays aligned to the coordinate frame.

THE NULL CONTROL. neither / loss_only have decomp_R_sites == [], so h does not depend
on lambda and all three blocks must be bit-identical across the 15 preferences. That is
checked explicitly and reported as block_drift (max |block(lam) - block(lam_0)|); it
must be exactly 0.0 for those arms. Their accuracy is then one constant repeated 15
times and any correlation computed from it would be probe noise, so they are reported
as a null control and kept out of the main table.

Results go to a dated directory, never into a checkpoint tree.

    python3 pareto_ssl/trifeature/semantic_steering_probe.py
    python3 pareto_ssl/trifeature/semantic_steering_probe.py --arms full lora_only --seeds 42
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as B  # noqa: E402

METHOD = "simclr_simplex_enc_decomp_R"
# (probe task -> which block feeds the probe -> the ground-truth factor it carries).
# The task also selects the pairing: PairProbeDataset builds (M1_i, M2_j) with R_i == R_j
# and labels it R / U1_i / U2_j, so each factor is read from the modality that owns it.
FACTORS = (("share", "R", "Shape"),
           ("unique1", "U1", "Deformation"),
           ("unique2", "U2", "Texture"))


def load_checkpoint(enc_dir, device, latent_dim, proj_dim):
    """Rebuild the decomp_R model exactly as probe_lambda_cond does.

    Deliberately a copy of that loader rather than a call into it: probe_lambda_cond
    is one 600-line function that always applies a read-out, and the whole point here
    is to not have one. The parts that can load the WRONG model silently are kept
    identical -- train_meta is authoritative for the conditioning sites (the filename
    says lora_enc_*.pth for every arm, including the plain-encoder ones), and
    rank/alpha must match training because `scale` is a float attribute, not a
    parameter, so a mismatch would load without error and score a different model.
    """
    tm = json.load(open(os.path.join(enc_dir, "train_meta.json")))
    if not tm.get("decomp_R", False):
        raise ValueError(f"{enc_dir} is not a decomp_R run")
    sites = tm.get("decomp_R_sites")
    if sites is None:                       # pre-ablation checkpoints
        sites = ["proj"] if tm.get("decomp_R_proj") else ["enc"]
    enc_cond, head_cond = ("enc" in sites), ("proj" in sites)
    B.set_ablation(tm.get("ablation", "full"))

    def _enc(name):
        if enc_cond:
            e = B.LoRAAlexNetEncoder(latent_dim, branches=tm.get("branches", 2),
                                     rank=tm.get("rank", 4)).to(device)
        else:
            e = B.AlexNetEncoder(latent_dim).to(device)
        e.load_state_dict(torch.load(os.path.join(enc_dir, name),
                                     map_location=device, weights_only=True))
        return e.eval()

    def _head(name):
        if head_cond:
            h = B.LoRADualProjectionHead(latent_dim, proj_dim,
                                         rank=tm.get("lora_rank", 4),
                                         alpha=tm.get("lora_alpha")).to(device)
        else:
            h = B.ProjectionHead(latent_dim, proj_dim).to(device)
        h.load_state_dict(torch.load(os.path.join(enc_dir, name),
                                     map_location=device, weights_only=True))
        return h.eval()

    return {"enc_m1": _enc("lora_enc_0.pth"), "enc_m2": _enc("lora_enc_1.pth"),
            "pr1": _head("proj_m1_r.pth"), "pr2": _head("proj_m2_r.pth"),
            "pu1": _head("proj_m1_u.pth"), "pu2": _head("proj_m2_u.pth"),
            "enc_cond": enc_cond, "head_cond": head_cond, "meta": tm}


@torch.no_grad()
def trunk_features(model, data_dir, task, split, device, batch_size, workers):
    """Conv-trunk output + labels. Independent of lambda, so computed once per split."""
    loader = DataLoader(B.PairProbeDataset(data_dir, split=split, task=task),
                        batch_size=batch_size, shuffle=False, num_workers=workers)
    H1, H2, Y = [], [], []
    for imgs, lbl in loader:
        m1, m2 = imgs[0].to(device), imgs[1].to(device)
        if model["enc_cond"]:
            H1.append(model["enc_m1"].feat(m1)); H2.append(model["enc_m2"].feat(m2))
        else:
            H1.append(model["enc_m1"](m1)); H2.append(model["enc_m2"](m2))
        Y.append(lbl.numpy() if isinstance(lbl, torch.Tensor) else np.asarray(lbl))
    return torch.cat(H1), torch.cat(H2), np.concatenate(Y)


@torch.no_grad()
def blocks_at(model, H1, H2, lam, batch_size):
    """The three FULL blocks at one encoder preference. No read-out of any kind."""
    w_r, w_u1, w_u2 = lam
    # each modality sees only its own unique coefficient, the routing used in training
    m1r, m1u = B._abl_mix(w_r, w_u1)
    m2r, m2u = B._abl_mix(w_r, w_u2)
    Rs, U1s, U2s = [], [], []
    for i in range(0, H1.shape[0], batch_size):
        f1, f2 = H1[i:i + batch_size], H2[i:i + batch_size]
        h1 = model["enc_m1"].head_mix_from_feat(f1, m1r, m1u) if model["enc_cond"] else f1
        h2 = model["enc_m2"].head_mix_from_feat(f2, m2r, m2u) if model["enc_cond"] else f2
        if model["head_cond"]:
            R1 = model["pr1"].forward_mix(h1, m1r, m1u)
            R2 = model["pr2"].forward_mix(h2, m2r, m2u)
            U1 = model["pu1"].forward_mix(h1, m1r, m1u)
            U2 = model["pu2"].forward_mix(h2, m2r, m2u)
        else:
            R1, R2 = model["pr1"](h1), model["pr2"](h2)
            U1, U2 = model["pu1"](h1), model["pu2"](h2)
        Rs.append(F.normalize((R1 + R2) / 2.0, dim=-1).cpu())
        U1s.append(U1.cpu()); U2s.append(U2.cpu())
    return {"R": torch.cat(Rs), "U1": torch.cat(U1s), "U2": torch.cat(U2s)}


def fisher_ratio(X, y):
    """trace(S_b) / trace(S_w) for the factor labels in a block.

    How much of the block's variance separates the factor's classes, as a plain
    descriptive statistic of the representation: no model is fitted, so it carries
    none of the few-shot probe's exemplar noise and it cannot saturate the way the
    full-train probe does. Both traces scale with ||x||^2 and the blocks are
    L2-normalised, so the ratio is comparable across preferences and arms.

    This is the quantity a few-shot probe is a noisy estimate of -- a factor that
    occupies more of the block's variance is easier to pick up from few examples.
    Computed on the held-out split as a description of the representation; nothing
    is selected with it.
    """
    mu = X.mean(0)
    sb = sw = 0.0
    for c in np.unique(y):
        Z = X[y == c]
        mc = Z.mean(0)
        sb += len(Z) * float(((mc - mu) ** 2).sum())
        sw += float(((Z - mc) ** 2).sum())
    return sb / sw if sw > 0 else float("nan")


def run_checkpoint(enc_dir, data_dir, device, latent_dim, proj_dim, batch_size,
                   workers, prefs, kshots, draw_seeds, eval_split):
    """One checkpoint -> accuracy at every (preference, factor, probe budget).

    WHY SEVERAL BUDGETS. With the full train split (k=0, ~10k pairs) a linear probe
    on the full 256-d block reaches 1.000 on all three factors at EVERY preference:
    the factor information is present everywhere and the measurement has no dynamic
    range. That is itself a finding, and it is kept, but a saturated number cannot
    show steering. The few-shot budgets are the ones with headroom, and sweeping k
    rather than trusting a single k=1 draw is what separates a trend from 1-shot
    noise.
    """
    model = load_checkpoint(enc_dir, device, latent_dim, proj_dim)
    out = {"enc_cond": model["enc_cond"], "head_cond": model["head_cond"],
           "ablation": model["meta"].get("ablation"),
           "decomp_R_sites": model["meta"].get("decomp_R_sites"),
           "kshots": list(kshots), "block_drift": {}, "block_dim": {},
           "n_train": {}, "n_eval": {}, "fisher": {}}
    for k in kshots:
        out[f"acc_k{k}"] = {}
        if k > 0:
            out[f"acc_k{k}_draws"] = {}

    for task, block, factor in FACTORS:
        H1tr, H2tr, ytr = trunk_features(model, data_dir, task, "train",
                                         device, batch_size, workers)
        H1te, H2te, yte = trunk_features(model, data_dir, task, eval_split,
                                         device, batch_size, workers)
        out["n_train"][task], out["n_eval"][task] = int(len(ytr)), int(len(yte))
        acc = {k: [] for k in kshots}
        draws = {k: [] for k in kshots if k > 0}
        fish = []
        ref_tr = ref_te = None
        drift = 0.0
        for lam in prefs:
            btr = blocks_at(model, H1tr, H2tr, lam, batch_size)[block]
            bte = blocks_at(model, H1te, H2te, lam, batch_size)[block]
            # lambda-invariance check: the blind arms must return the SAME tensor
            if ref_te is None:
                ref_tr, ref_te = btr.clone(), bte.clone()
                out["block_dim"][task] = int(bte.shape[-1])
                same = False
            else:
                d = max(float((bte - ref_te).abs().max()),
                        float((btr - ref_tr).abs().max()))
                drift = max(drift, d)
                same = (d == 0.0)
            if same:
                # Bit-identical input and _probe is deterministic, so re-fitting
                # would return the same number by construction. Copying is exact,
                # and it is what makes the lambda-blind arms affordable.
                for k in kshots:
                    acc[k].append(acc[k][0])
                    if k > 0:
                        draws[k].append(list(draws[k][0]))
                fish.append(fish[0])
                continue
            tr, te = btr.numpy(), bte.numpy()
            fish.append(round(fisher_ratio(te, yte), 6))
            for k in kshots:
                if k == 0:
                    acc[k].append(round(float(B._probe(tr, ytr, te, yte, k_shot=0)), 4))
                    continue
                v = [float(B._probe(tr, ytr, te, yte, k_shot=k, subsample_seed=sd))
                     for sd in draw_seeds]
                draws[k].append([round(x, 4) for x in v])
                acc[k].append(round(float(np.mean(v)), 4))
        for k in kshots:
            out[f"acc_k{k}"][task] = acc[k]
            if k > 0:
                out[f"acc_k{k}_draws"][task] = draws[k]
        out["fisher"][task] = fish
        out["block_drift"][task] = drift
        rng = "  ".join(f"k{k}=[{min(acc[k]):.3f},{max(acc[k]):.3f}]" for k in kshots)
        print(f"      {factor:<12} <- {block:<3} dim={out['block_dim'][task]:3d} "
              f"{rng}  fisher=[{min(fish):.3f},{max(fish):.3f}]  "
              f"block_drift={drift:.3e}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts_root", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--arms", nargs="+",
                    default=["neither", "loss_only", "lora_only", "full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--data_dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--proj_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--simplex_side", type=int, default=5)
    ap.add_argument("--eval_split", default="test")
    ap.add_argument("--kshots", nargs="+", type=int, default=[0, 1, 2, 5, 10, 25],
                    help="probe budgets, in exemplars per class. 0 = the full train "
                         "split. 1 is the reported Trifeature protocol. The extra "
                         "budgets cost almost nothing (the features are already "
                         "extracted) and show whether a trend survives the budget.")
    ap.add_argument("--draw_seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46],
                    help="which exemplars each few-shot probe keeps. The reported "
                         "protocol uses 42 alone; a single draw of k images per class "
                         "is too noisy to carry a 15-point trend, so every budget is "
                         "averaged over these draws and the per-draw values kept.")
    args = ap.parse_args()

    prefs = [tuple(p) for p in B.simplex_grid(args.simplex_side)]
    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_semantic_steering"
    os.makedirs(out_dir, exist_ok=True)
    print(f"{len(prefs)} encoder preferences x 3 factors, full blocks, no read-out")
    print(f"eval split: {args.eval_split}   data: {args.data_dir}   -> {out_dir}/")

    for arm in args.arms:
        for seed in args.seeds:
            enc_dir = os.path.join(args.parts_root, f"{arm}_s{seed}", METHOD)
            if not os.path.isdir(enc_dir):
                print(f"  [{arm} s{seed}] no checkpoint at {enc_dir} -- skipping")
                continue
            dst = os.path.join(out_dir, f"{arm}_s{seed}.json")
            if os.path.exists(dst):
                print(f"  [{arm} s{seed}] already done -- {dst}")
                continue
            print(f"\n  [{arm} s{seed}] {enc_dir}", flush=True)
            res = run_checkpoint(enc_dir, args.data_dir, args.device, args.latent_dim,
                                 args.proj_dim, args.batch_size, args.workers, prefs,
                                 args.kshots, args.draw_seeds, args.eval_split)
            json.dump({"arm": arm, "seed": seed, "enc_dir": enc_dir,
                       "eval_split": args.eval_split,
                       "draw_seeds": args.draw_seeds,
                       "preferences": [list(p) for p in prefs], **res},
                      open(dst, "w"), indent=2)
    print(f"\nwrote -> {out_dir}/")


if __name__ == "__main__":
    main()
