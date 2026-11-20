#!/usr/bin/env python3
"""Projection-head blocks + a FIXED readout, across the 2-simplex.

    "whether the preference coordinates control the intended shared and
     modality-specific information [...] accuracy changes with a fixed readout
     show that encoder conditioning affects performance but do not directly
     establish the intended information-level behavior."   -- Reviewer 2AJ7

STEER's self-supervised objectives operate on the PROJECTION HEADS, not on the
raw encoder output, and nothing constrains the encoder to forget a
non-prioritised factor. This probes the level the objective actually touches,
while holding the readout constant so the preference can only act inside the
encoder.

Three 256-d blocks, assembled exactly as benchmark.py:_extract assembles them:

    R  = normalize( (r1(h1) + r2(h2)) / 2 )      # renormalised after averaging
    U1 = u1(h1)
    U2 = u2(h2)

    h_m = normalize( classifier_mix(conv(x_m), w_R, w_U{m}) )

Three FIXED readout configurations, the SAME coordinates at every preference:

    concat768   normalize([ R          ; U1         ; U2         ])
    equal255    normalize([ R[:, :85]  ; U1[:, :85] ; U2[:, :85] ])
    equal96     normalize([ R[:, :32]  ; U1[:, :32] ; U2[:, :32] ])

No preference-dependent dimension allocation, no sqrt(lambda) block scaling, no
preference weighting of any kind after the encoder. `concat768` is identical to
benchmark.py's `_READOUT == "none"` branch, so the two agree by construction.

Probe protocol: fit on train, select C on validation, report on the held-out
test split, features standardised per dimension -- the same StandardScaler +
LogisticRegression protocol as benchmark.py:_probe. `--scale global` repeats
everything with a single scalar rescaling instead, because per-dimension
z-scoring equalises the three blocks and therefore erases the relative weight
the concat gives them; both are reported and neither is selected on test.

Held-out cross-entropy is reported alongside accuracy because accuracy
saturates on Trifeature, and from it a variational lower bound
I(z;Y) >= H(Y) - CE_test, in bits. That is a lower bound achieved by one
particular linear decoder: NOT mutual information and NOT a PID quantity.

Nothing is retrained; checkpoints are opened read-only; output goes to a fresh
dated directory.

Usage:
    python3 pareto_ssl/ablations/head_fixed_readout_probe.py \
        --out Output_local/reprobe_20261118_head_fixed
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import torch.nn.functional as F                                     # noqa: E402
from pareto_ssl.benchmark import simplex_grid                       # noqa: E402
from pareto_ssl.ablations.encoder_information_probe import (        # noqa: E402
    ARMS, SEEDS, FACTORS, C_GRID, conv_feats, entropy_bits, load_images,
    load_run, mix_coeffs, norm_grid, probe_block, reps_at)

# (name, dimensions kept from EACH of the three blocks)
CONFIGS = [("concat768", 256), ("equal255", 85), ("equal96", 32)]


def readout(R, U1, U2, k):
    """The fixed readout: same coordinates at every preference, then normalise."""
    if k >= R.shape[-1]:
        z = torch.cat([R, U1, U2], dim=-1)
    else:
        z = torch.cat([R[:, :k], U1[:, :k], U2[:, :k]], dim=-1)
    return F.normalize(z, dim=-1)


def run_one(arm, seed, part, images, device, grid, out_dir, scale, normalize):
    t0 = time.time()
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(part, device)

    feats, labs = {}, {}
    for split in ("train", "val", "test"):
        X1, X2, yr, y1, y2 = images[split]
        feats[split] = conv_feats(enc1, enc2, X1, X2, enc_cond)
        labs[split] = {"share": yr, "unique1": y1, "unique2": y2}
    n_class = int(max(labs["train"]["share"].max(), labs["train"]["unique1"].max(),
                      labs["train"]["unique2"].max())) + 1

    # the three blocks at every preference
    blocks = {}
    for split in ("train", "val", "test"):
        f1, f2 = feats[split]
        blocks[split] = [reps_at(p, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2,
                                 enc_cond, normalize=normalize)[2:]
                         for p in grid]

    # measured invariance: the blind arms must be bit-identical across lambda
    inv = {}
    for bi, bn in enumerate(("R", "U1", "U2")):
        base = blocks["test"][0][bi]
        inv[f"{bn}_max_abs_dev"] = float(max(
            (blocks["test"][i][bi] - base).abs().max().item()
            for i in range(1, len(grid))))

    rows = []
    for cfg, k in CONFIGS:
        Z = {s: torch.stack([readout(*blocks[s][i], k) for i in range(len(grid))])
             for s in ("train", "val", "test")}
        for task, _nice in FACTORS:
            y = {s: labs[s][task] for s in ("train", "val", "test")}
            acc, ce, cs, vacc = probe_block(Z, y, n_class, device, scale=scale,
                                            return_val=True)
            H = entropy_bits(y["test"], n_class)
            for li, p in enumerate(grid):
                rows.append({
                    "arm": arm, "seed": seed, "config": cfg, "dim": int(3 * k),
                    "task": task, "lam_R": p[0], "lam_U1": p[1], "lam_U2": p[2],
                    "test_acc": float(acc[li]), "val_acc": float(vacc[li]),
                    "test_ce_bits": float(ce[li]), "H_bits": H,
                    "mi_lb_bits": float(max(0.0, H - ce[li])),
                    "best_C": float(cs[li]), "scale": scale,
                })

    rec = {"arm": arm, "seed": seed, "ablation": tm.get("ablation"),
           "decomp_R_sites": tm.get("decomp_R_sites"), "enc_conditioned": enc_cond,
           "normalize_mix": bool(normalize), "scale": scale, "n_class": n_class,
           "configs": [{"name": c, "per_block": k, "dim": 3 * k}
                       for c, k in CONFIGS],
           "n_train": int(len(labs["train"]["share"])),
           "n_val": int(len(labs["val"]["share"])),
           "n_test": int(len(labs["test"]["share"])),
           "c_grid": list(C_GRID), "block_lambda_invariance": inv,
           "seconds": round(time.time() - t0, 1), "rows": rows}
    with open(os.path.join(out_dir, f"{arm}_s{seed}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[{arm} s{seed}] enc_cond={enc_cond} "
          f"R-dev={inv['R_max_abs_dev']:.2e} {rec['seconds']}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--data", default="CoMM/data/tri15_corr00",
                    help="tri15_corr00 (2800 records) is the set the benchmark "
                         "actually reads and the set these checkpoints were "
                         "trained on. trifeatures_15shapes_corr00 (50000) has the "
                         "SAME filenames but different images and labels.")
    ap.add_argument("--out", default="Output_local/reprobe_20261118_head_fixed")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--scale", default="perdim", choices=["perdim", "global"])
    ap.add_argument("--normalize-mix", action="store_true",
                    help="inference-time normalised adapter coefficients")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = simplex_grid(5)
    if a.normalize_mix:
        grid = norm_grid(grid)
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
                                a.scale, a.normalize_mix)

    if all_rows:
        p = os.path.join(a.out, "fixed_readout_measures.csv")
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
        print(f"wrote {len(all_rows)} rows -> {p}")


if __name__ == "__main__":
    main()
