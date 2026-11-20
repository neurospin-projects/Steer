#!/usr/bin/env python3
"""Encoder preference vs READOUT preference, with the original Table-1 protocol.

Step 1 reproduces the reported 15-point landscape exactly: adaptive `dim`
readout, encoder preference == readout preference, 1-shot, the original
sampling and the original linear probe. The reproduction is checked against the
stored `results_readout_dim.json` of the same checkpoints before anything else
is interpreted.

Step 2 decouples the two. The readout is PINNED at one vertex -- for
deformation (0,1,0), i.e. the entire 256-d U1 head and nothing else; for
texture (0,0,1); for shape (1,0,0) -- and the ENCODER preference is swept over
all 15 operating points. The question is whether each factor peaks at its own
ENCODER preference once the readout can no longer move.

Everything that can be imported from benchmark.py is imported, not reimplemented:

    _probe              the original StandardScaler + LogisticRegression probe,
                        C selected on an 80/20 split of the k-shot train set
    _kshot_subsample    the original 1-shot sampling (rng default_rng(seed))
    _dim_split          the original largest-remainder dimension allocation
    _select_dims        the original coordinate selection
    PairProbeDataset    the original pair construction (rng 42, max_pairs 10000);
                        its pair list does NOT depend on `task`, only the label
                        does, so one decode serves all three tasks
    _EVAL / _remap      the original preprocessing and path handling

Only the extraction loop is local, because benchmark.py's `_extract` is a
closure inside `probe_lambda_cond` and cannot be called with an encoder
preference that differs from the readout preference. It mirrors that closure
line for line; step 1 is what proves it.

Usage:
    python3 pareto_ssl/ablations/encoder_vs_readout_preference.py \
        --out Output_local/reprobe_20261118_enc_vs_readout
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from pareto_ssl.benchmark import (_dim_split, _probe, _select_dims,   # noqa: E402
                                  simplex_grid)
from pareto_ssl.ablations.encoder_information_probe import (          # noqa: E402
    conv_feats, load_images, load_run, reps_at)

CONV_BS = [512]   # forward batch size; see the numerical-noise check in REPORT
TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
# the readout each task is pinned to in step 2
PIN = {"share": (1.0, 0.0, 0.0), "unique1": (0.0, 1.0, 0.0),
       "unique2": (0.0, 0.0, 1.0)}


def readout_dim(blocks, p_readout, proj_dim=256):
    """benchmark.py:_extract's `dim` branch, verbatim.

    At a vertex the allocation is (256,0,0) / (0,256,0) / (0,0,256), so the
    readout is one entire 256-d head and nothing else -- which is exactly the
    fixed readout step 2 asks for.
    """
    n = _dim_split(p_readout, proj_dim)
    parts = [_select_dims(b, k, "dim", key=(p_readout, bi))
             for bi, (b, k) in enumerate(zip(blocks, n)) if k > 0]
    return F.normalize(torch.cat(parts, dim=-1), dim=-1).numpy()


def run_seed(label, part, images, device, grid, k_shot, subsample_seeds,
             enc_alpha="meta", pin_encoder=None):
    t0 = time.time()
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(part, device,
                                                            enc_alpha=enc_alpha)
    _scale = float(enc1.classifier.scale) if enc_cond else 1.0

    feats, labs = {}, {}
    for split in ("train", "test"):
        X1, X2, yr, y1, y2 = images[split]
        feats[split] = conv_feats(enc1, enc2, X1, X2, enc_cond,
                                  batch_size=CONV_BS[0])
        labs[split] = {"share": yr, "unique1": y1, "unique2": y2}

    # the three 256-d blocks at every ENCODER preference
    blk = {}
    for split in ("train", "test"):
        f1, f2 = feats[split]
        blk[split] = [tuple(x.cpu() for x in
                            reps_at(p, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2,
                                    enc_cond)[2:])
                      for p in grid]

    rows = []

    def probe(enc_i, p_ro, task, step):
        tr = readout_dim(blk["train"][enc_i], p_ro)
        te = readout_dim(blk["test"][enc_i], p_ro)
        trl, tel = labs["train"][task], labs["test"][task]
        for sd in subsample_seeds:
            acc = _probe(tr, trl, te, tel, k_shot=k_shot, subsample_seed=sd)
            rows.append({
                "run": label, "step": step, "task": task,
                "enc_R": grid[enc_i][0], "enc_U1": grid[enc_i][1],
                "enc_U2": grid[enc_i][2],
                "ro_R": p_ro[0], "ro_U1": p_ro[1], "ro_U2": p_ro[2],
                "k_shot": k_shot, "subsample_seed": sd,
                "test_acc": round(float(acc), 6),
                "enc_conditioned": enc_cond,
                "enc_adapter_scale": _scale,
                # total adapter coefficient mass handed to each modality's LoRA
                # pair: m1 gets (lam_R, lam_U1), m2 gets (lam_R, lam_U2). At the
                # OPPOSITE modality's vertex both of a modality's coefficients
                # are 0 and that encoder reduces to its base weights.
                "mass_m1": grid[enc_i][0] + grid[enc_i][1],
                "mass_m2": grid[enc_i][0] + grid[enc_i][2],
            })

    # ---- step 1: encoder preference == readout preference (the reported setup)
    for i in range(len(grid)):
        for task in TASKS:
            probe(i, grid[i], task, "step1_coupled")

    # ---- step 2: readout PINNED at the task's vertex, encoder swept ---------
    for task in TASKS:
        for i in range(len(grid)):
            probe(i, PIN[task], task, "step2_readout_pinned")

    # ---- step 3: ENCODER pinned at one compromise, readout swept ------------
    # The transpose of step 2, and the "fixed-compromise encoder + adaptive
    # read-out" control: one single encoder serves every preference, and only the
    # read-out moves. benchmark.py has set_enc_lambda() for exactly this; here the
    # encoder preference is simply a constant while the read-out walks the grid.
    # The encoder preference is pinned OUTSIDE the grid at the centroid, so no
    # operating point is privileged.
    if pin_encoder is not None:
        enc1b, enc2b = enc1, enc2
        blkc = {}
        for split in ("train", "test"):
            f1, f2 = feats[split]
            blkc[split] = tuple(x.cpu() for x in
                                reps_at(pin_encoder, f1, f2, enc1b, enc2b,
                                        pr1, pr2, pu1, pu2, enc_cond)[2:])
        for task in TASKS:
            for i, p_ro in enumerate(grid):
                tr = readout_dim(blkc["train"], p_ro)
                te = readout_dim(blkc["test"], p_ro)
                trl, tel = labs["train"][task], labs["test"][task]
                for sd in subsample_seeds:
                    acc = _probe(tr, trl, te, tel, k_shot=k_shot,
                                 subsample_seed=sd)
                    rows.append({
                        "run": label, "step": "step3_encoder_pinned",
                        "task": task,
                        "enc_R": pin_encoder[0], "enc_U1": pin_encoder[1],
                        "enc_U2": pin_encoder[2],
                        "ro_R": p_ro[0], "ro_U1": p_ro[1], "ro_U2": p_ro[2],
                        "k_shot": k_shot, "subsample_seed": sd,
                        "test_acc": round(float(acc), 6),
                        "enc_conditioned": enc_cond,
                        "enc_adapter_scale": _scale,
                        "mass_m1": pin_encoder[0] + pin_encoder[1],
                        "mass_m2": pin_encoder[0] + pin_encoder[2],
                    })

    print(f"[{label}] enc_cond={enc_cond} {len(rows)} probes "
          f"{time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default="Output_local/reprobe_20261118_enc_vs_readout")
    ap.add_argument("--runs", default=",".join(
        f"reported_s{s}=pareto_ssl/results_corr_sweep/_parts/"
        f"corr00_simclr_simplex_enc_decomp_R_s{s}_lc05/simclr_simplex_enc_decomp_R"
        for s in (42, 43, 44, 45, 46)))
    ap.add_argument("--conv-bs", type=int, default=512)
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--pin-encoder", default="",
                    help='e.g. "0.3333,0.3333,0.3334" -- adds step 3: one FIXED '
                         'compromise encoder, read-out swept over all 15 points. '
                         'Empty = skip step 3 (previous behaviour).')
    ap.add_argument("--enc-alpha", default="meta",
                    help='encoder adapter forward scale alpha/r. "meta" = '
                         'train_meta lora_alpha=8 -> scale 2.0, the strength the '
                         'checkpoint was TRAINED at. "none" = scale 1.0, which is '
                         'what benchmark.py:_load_enc builds and therefore what '
                         'EVERY reported Trifeature number was computed with.')
    ap.add_argument("--subsample-seeds", default="42",
                    help="42 alone is the ORIGINAL procedure; add more for a "
                         "robustness column, reported separately")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = simplex_grid(5)
    sds = [int(x) for x in a.subsample_seeds.split(",")]
    _ea = None if a.enc_alpha.lower() == "none" else (
        "meta" if a.enc_alpha == "meta" else float(a.enc_alpha))
    _pin = (tuple(float(x) for x in a.pin_encoder.split(","))
            if a.pin_encoder else None)
    CONV_BS[0] = a.conv_bs
    torch.manual_seed(0)

    images = {}
    for split in ("train", "test"):
        t = time.time()
        images[split] = load_images(a.data, split, device)
        print(f"[images] {split}: {images[split][0].shape[0]} pairs "
              f"in {time.time() - t:.0f}s", flush=True)

    rows = []
    for spec in a.runs.split(","):
        lab, path = spec.split("=", 1)
        if not os.path.isdir(path):
            print(f"[skip] {path}", flush=True); continue
        rows += run_seed(lab, path, images, device, grid, a.k_shot, sds,
                         enc_alpha=_ea, pin_encoder=_pin)

    p = os.path.join(a.out, "enc_vs_readout.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {p}")


if __name__ == "__main__":
    main()
