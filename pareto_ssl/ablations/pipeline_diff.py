#!/usr/bin/env python3
"""Byte-level diff between benchmark.py's own probe inputs and the local path.

`benchmark._probe` is wrapped so that every (train features, train labels, test
features, test labels) tuple it is handed inside `probe_lambda_cond` is captured.
`encoder_vs_readout_preference.py`'s extraction is then run on the same
checkpoint and the two sets of arrays are compared elementwise. Whatever the
reproduction gap is, it has to show up in one of: labels, row order, feature
values, or the probe call itself.
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import pareto_ssl.benchmark as B
from pareto_ssl.benchmark import (_dim_split, _select_dims, probe_lambda_cond,
                                  set_ablation, set_readout, simplex_grid)
from pareto_ssl.ablations.encoder_information_probe import (
    conv_feats, load_images, load_run, reps_at)

TASKS = ["share", "unique1", "unique2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CoMM/data/tri15_corr00")
    ap.add_argument("--enc", default="pareto_ssl/results_corr_sweep/_parts/"
                    "corr00_simclr_simplex_enc_decomp_R_s42_lc05/"
                    "simclr_simplex_enc_decomp_R")
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--conv-bs", type=int, default=512)
    ap.add_argument("--reps-bs", type=int, default=4096)
    ap.add_argument("--enc-alpha", default="meta",
                    help='"meta" = train_meta lora_alpha (scale 2.0, as TRAINED); '
                         '"none" = scale 1.0, as benchmark.py:_load_enc builds it')
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = simplex_grid(5)

    # ---- capture every probe input the ORIGINAL code produces ---------------
    cap = []
    orig = B._probe

    def spy(tr_f, tr_l, te_f, te_l, **kw):
        cap.append(dict(tr_f=np.asarray(tr_f), tr_l=np.asarray(tr_l),
                        te_f=np.asarray(te_f), te_l=np.asarray(te_l), kw=dict(kw)))
        return orig(tr_f, tr_l, te_f, te_l, **kw)

    B._probe = spy
    set_readout("dim"); B._EVAL_SPLIT[0] = "test"; B.set_probe_configs(None)
    set_ablation("full")
    probe_lambda_cond(a.enc, a.data, device, latent_dim=512,
                      batch_size=a.batch_size, k_shot=a.k_shot, proj_dim=256)
    B._probe = orig
    print(f"captured {len(cap)} probe calls (expect {len(grid)*3})")
    print("probe kwargs:", cap[0]["kw"])

    # order of calls: for p in prefs: for task in TASKS
    ref = {}
    for i, p in enumerate(grid):
        for j, t in enumerate(TASKS):
            ref[(p, t)] = cap[i * 3 + j]

    # ---- the LOCAL path ----------------------------------------------------
    _ea = None if a.enc_alpha.lower() == "none" else (
        "meta" if a.enc_alpha == "meta" else float(a.enc_alpha))
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(a.enc, device,
                                                            enc_alpha=_ea)
    print(f"\n  local encoder adapter scale = "
          f"{enc1.classifier.scale}   (train_meta lora_alpha={tm.get('lora_alpha')}, "
          f"rank={tm.get('lora_rank')})")
    images, feats, labs = {}, {}, {}
    for split in ("train", "test"):
        images[split] = load_images(a.data, split, device)
        X1, X2, yr, y1, y2 = images[split]
        feats[split] = conv_feats(enc1, enc2, X1, X2, enc_cond,
                                  batch_size=a.conv_bs)
        labs[split] = {"share": yr, "unique1": y1, "unique2": y2}

    def mine(p, split):
        f1, f2 = feats[split]
        blocks = tuple(x.cpu() for x in
                       reps_at(p, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2,
                               enc_cond, bs=a.reps_bs)[2:])
        n = _dim_split(p, 256)
        parts = [_select_dims(b, k, "dim", key=(p, bi))
                 for bi, (b, k) in enumerate(zip(blocks, n)) if k > 0]
        return F.normalize(torch.cat(parts, dim=-1), dim=-1).numpy()

    print("\n--- shapes / labels ---")
    for split in ("train", "test"):
        r = ref[(grid[0], "share")]
        key = "tr" if split == "train" else "te"
        print(f"  {split:<6} original feats {r[key+'_f'].shape}  labels {r[key+'_l'].shape}"
              f"   local feats {mine(grid[0], split).shape}  "
              f"labels {labs[split]['share'].shape}")
    for t in TASKS:
        for split, key in (("train", "tr"), ("test", "te")):
            lo = np.asarray(labs[split][t])
            lr = ref[(grid[0], t)][key + "_l"]
            same = lo.shape == lr.shape and bool((lo == lr).all())
            print(f"  labels {t:<8} {split:<6} identical={same}"
                  + ("" if same else f"   n_diff={int((lo != lr).sum()) if lo.shape==lr.shape else 'shape'}"))

    print("\n--- features, per preference (original vs local) ---")
    print(f"  {'λ':<22}{'D':>5}{'max|Δ|':>12}{'mean|Δ|':>12}{'rel RMS':>12}")
    worst = 0.0
    for p in grid:
        A = ref[(p, "share")]["te_f"]
        Mx = mine(p, "test")
        if A.shape != Mx.shape:
            print(f"  ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})  SHAPE {A.shape} vs {Mx.shape}")
            continue
        d = np.abs(A - Mx)
        rel = float(np.sqrt((d ** 2).mean()) / np.sqrt((A ** 2).mean()))
        worst = max(worst, float(d.max()))
        print(f"  ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})       {A.shape[1]:>5}"
              f"{d.max():>12.3e}{d.mean():>12.3e}{rel:>12.3e}")
    print(f"\n  worst max|Δ| over all preferences: {worst:.3e}")


if __name__ == "__main__":
    main()
