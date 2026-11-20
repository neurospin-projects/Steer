#!/usr/bin/env python3
"""Projection-head blocks + a FIXED readout, in the paper's k-SHOT regime.

The full-supervision version of this experiment (head_fixed_readout_probe.py)
found every factor at 97-100 % at every preference: accuracy has no resolution
there. The reported Trifeature table does NOT use full supervision -- every
Trifeature launcher passes `--probe_shots 1` (run_trifeature_corr.slurm:142),
i.e. ONE training exemplar per class. That is where the table's dynamic range
(29 %, 37 %) comes from. This re-runs the fixed-readout experiment in that
regime, so the question "does lambda_c control factor c" is asked under the
label budget the paper's numbers were produced under.

Everything else is unchanged from the full-supervision version:

    R  = normalize( (r1(h1) + r2(h2)) / 2 )      U1 = u1(h1)      U2 = u2(h2)

    concat768  normalize([ R         ; U1         ; U2         ])
    equal255   normalize([ R[:, :85] ; U1[:, :85] ; U2[:, :85] ])
    equal96    normalize([ R[:, :32] ; U1[:, :32] ; U2[:, :32] ])

the same coordinates at every preference, no preference-dependent allocation,
no sqrt(lambda) scaling. The preference acts only through W(lambda) inside the
encoder.

TWO THINGS THE PAPER'S PROTOCOL DOES THAT ARE NOT SAFE TO COPY BLIND
--------------------------------------------------------------------
1. It draws ONE k-shot subsample, from `np.random.default_rng(42)`, the same
   one for every run in the project. At 1 shot x 10 classes the score depends
   heavily on which 10 images those are. Here `--draws` independent subsamples
   are drawn and every statistic is averaged over them; `--paper-draw` adds the
   paper's exact single draw as a separate, clearly-labelled row.
2. It selects C by splitting the k-shot subsample 80/20, which at 1 shot leaves
   2 points. Here C is selected on the FULL validation split, as the request
   specifies, and the reported model is the one fit on the k-shot train alone.

The subsample indices are drawn ONCE per (draw, task) from the training labels
and reused at all 15 preferences, so a preference comparison is never confounded
by which exemplars were seen.

Usage:
    python3 pareto_ssl/ablations/head_fixed_readout_kshot_probe.py \
        --shots 1 --draws 20 --out Output_local/reprobe_20261118_head_fixed_1shot
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from pareto_ssl.benchmark import simplex_grid                       # noqa: E402
from pareto_ssl.ablations.encoder_information_probe import (        # noqa: E402
    ARMS, SEEDS, FACTORS, C_GRID, conv_feats, entropy_bits, load_images,
    load_run, reps_at)
from pareto_ssl.ablations.head_fixed_readout_probe import (         # noqa: E402
    CONFIGS, readout)


def kshot_indices(labels, k, rng):
    """k exemplars per class, as benchmark.py:_kshot_subsample draws them."""
    lab = np.asarray(labels)
    return np.concatenate([rng.choice(np.where(lab == c)[0],
                                      size=min(k, int((lab == c).sum())),
                                      replace=False)
                           for c in np.unique(lab)])


def _fit_kshot(Ztr, ytr_full, idx, Zva, yva, Zte, yte, n_class, c_grid,
               steps=400, device="cuda", scale="perdim"):
    """Fit (n_pref x n_draw x |c_grid|) softmax regressions on k-shot subsets.

    Ztr/Zva/Zte are (n_pref, N, D). `idx` is (n_draw, m): the SAME exemplar
    indices at every preference. The standardiser is fitted on each problem's
    own k-shot subset, which is what StandardScaler does in benchmark.py:_probe,
    and applied to val/test inside the evaluation loop -- expanding val/test to
    one copy per problem would be hundreds of GB at these problem counts.

    Returns per (pref, draw): test top-1, test CE in bits, chosen C, val top-1.
    """
    P, _, D = Ztr.shape
    Dr, m = idx.shape
    nC = len(c_grid)
    K = P * Dr * nC

    ii = torch.as_tensor(idx, device=device).long()
    Xtr = Ztr[:, ii.reshape(-1), :].view(P, Dr, m, D)                # (P,Dr,m,D)
    mu = Xtr.mean(2, keepdim=True)
    if scale == "global":
        sd = (Xtr - mu).pow(2).mean((2, 3), keepdim=True).sqrt().clamp_min(1e-6)
    else:
        sd = Xtr.std(2, keepdim=True).clamp_min(1e-6)
    Xtr = ((Xtr - mu) / sd).unsqueeze(2).expand(P, Dr, nC, m, D).reshape(K, m, D)

    y = torch.as_tensor(np.asarray(ytr_full)[idx], device=device).long()  # (Dr,m)
    ytr = y.unsqueeze(0).unsqueeze(2).expand(P, Dr, nC, m).reshape(K, m)

    lam = torch.tensor([1.0 / (2.0 * c * m) for _ in range(P * Dr) for c in c_grid],
                       device=device).view(K)

    W = torch.zeros(K, D, n_class, device=device, requires_grad=True)
    b = torch.zeros(K, 1, n_class, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        lg = torch.baddbmm(b, Xtr, W)
        ce = F.cross_entropy(lg.reshape(-1, n_class), ytr.reshape(-1),
                             reduction="none").view(K, m).mean(1)
        (ce + lam * (W ** 2).sum((1, 2))).sum().backward()
        opt.step(); sch.step()

    Wv = W.detach().view(P, Dr, nC, D, n_class)
    bv = b.detach().view(P, Dr, nC, 1, n_class)
    out = {}
    with torch.no_grad():
        for name, Z, yy in (("va", Zva, yva), ("te", Zte, yte)):
            yt = torch.as_tensor(np.asarray(yy), device=device).long()
            A = torch.empty(P, Dr, nC, device=device)
            C = torch.empty(P, Dr, nC, device=device)
            for p in range(P):
                # standardise with each problem's own k-shot statistics
                Xs = (Z[p].unsqueeze(0) - mu[p]) / sd[p]      # (Dr, N, D)
                lg = torch.einsum("dnf,dcfk->dcnk", Xs, Wv[p]) + bv[p]
                A[p] = (lg.argmax(-1) == yt).float().mean(-1)
                C[p] = F.cross_entropy(lg.reshape(-1, n_class),
                                       yt.repeat(Dr * nC), reduction="none"
                                       ).view(Dr, nC, -1).mean(-1) / math.log(2.0)
            out[name] = (A, C)
    va_acc = out["va"][0]
    pick = va_acc.argmax(-1)                                          # (P, Dr)
    g = pick.unsqueeze(-1)
    return (out["te"][0].gather(-1, g).squeeze(-1).cpu().numpy(),
            out["te"][1].gather(-1, g).squeeze(-1).cpu().numpy(),
            np.asarray(c_grid)[pick.cpu().numpy()],
            va_acc.gather(-1, g).squeeze(-1).cpu().numpy())


def run_one(arm, seed, part, images, device, grid, out_dir, args):
    t0 = time.time()
    enc1, enc2, pr1, pr2, pu1, pu2, enc_cond, tm = load_run(part, device)

    feats, labs = {}, {}
    for split in ("train", "val", "test"):
        X1, X2, yr, y1, y2 = images[split]
        feats[split] = conv_feats(enc1, enc2, X1, X2, enc_cond)
        labs[split] = {"share": yr, "unique1": y1, "unique2": y2}
    n_class = int(max(labs["train"]["share"].max(), labs["train"]["unique1"].max(),
                      labs["train"]["unique2"].max())) + 1

    blocks = {}
    for split in ("train", "val", "test"):
        f1, f2 = feats[split]
        blocks[split] = [reps_at(p, f1, f2, enc1, enc2, pr1, pr2, pu1, pu2,
                                 enc_cond)[2:] for p in grid]

    inv = {}
    for bi, bn in enumerate(("R", "U1", "U2")):
        base = blocks["test"][0][bi]
        inv[f"{bn}_max_abs_dev"] = float(max(
            (blocks["test"][i][bi] - base).abs().max().item()
            for i in range(1, len(grid))))

    # exemplar draws: fixed per (task, draw) and shared by all 15 preferences
    draws = {}
    for task, _ in FACTORS:
        rs = [np.random.default_rng(1000 + d) for d in range(args.draws)]
        ix = [kshot_indices(labs["train"][task], args.shots, r) for r in rs]
        tags = [f"d{d}" for d in range(args.draws)]
        if args.paper_draw:
            ix.append(kshot_indices(labs["train"][task], args.shots,
                                    np.random.default_rng(42)))
            tags.append("paper_rng42")
        draws[task] = (np.stack(ix), tags)

    rows = []
    for cfg, k in CONFIGS:
        Z = {s: torch.stack([readout(*blocks[s][i], k) for i in range(len(grid))])
             for s in ("train", "val", "test")}
        for task, _ in FACTORS:
            idx, tags = draws[task]
            acc, ce, cs, vacc = _fit_kshot(
                Z["train"], labs["train"][task], idx,
                Z["val"], labs["val"][task], Z["test"], labs["test"][task],
                n_class, C_GRID, device=device, scale=args.scale)
            H = entropy_bits(labs["test"][task], n_class)
            for li, p in enumerate(grid):
                for di, tag in enumerate(tags):
                    rows.append({
                        "arm": arm, "seed": seed, "config": cfg, "dim": int(3 * k),
                        "task": task, "shots": args.shots, "draw": tag,
                        "lam_R": p[0], "lam_U1": p[1], "lam_U2": p[2],
                        "test_acc": float(acc[li, di]),
                        "val_acc": float(vacc[li, di]),
                        "test_ce_bits": float(ce[li, di]), "H_bits": H,
                        "mi_lb_bits": float(max(0.0, H - ce[li, di])),
                        "best_C": float(cs[li, di]), "scale": args.scale,
                    })

    rec = {"arm": arm, "seed": seed, "ablation": tm.get("ablation"),
           "decomp_R_sites": tm.get("decomp_R_sites"), "enc_conditioned": enc_cond,
           "shots": args.shots, "n_draws": args.draws,
           "paper_draw_included": bool(args.paper_draw), "scale": args.scale,
           "n_class": n_class, "prefs_per_batch": tm.get("prefs_per_batch"),
           "configs": [{"name": c, "per_block": kk, "dim": 3 * kk}
                       for c, kk in CONFIGS],
           "c_grid": list(C_GRID), "block_lambda_invariance": inv,
           "seconds": round(time.time() - t0, 1), "rows": rows}
    with open(os.path.join(out_dir, f"{arm}_s{seed}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[{arm} s{seed}] enc_cond={enc_cond} R-dev={inv['R_max_abs_dev']:.2e} "
          f"{rec['seconds']}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--data", default="CoMM/data/tri15_corr00",
                    help="tri15_corr00 (2800 records) is the set the benchmark "
                         "actually reads and the set these checkpoints were "
                         "trained on. trifeatures_15shapes_corr00 (50000) has the "
                         "SAME filenames but different images and labels.")
    ap.add_argument("--out", default="Output_local/reprobe_20261118_head_fixed_1shot")
    ap.add_argument("--runs", default=None,
                    help="explicit 'label=dir,label=dir' run directories, for "
                         "checkpoint families whose layout is not "
                         "<arm>_s<seed>/simclr_simplex_enc_decomp_R (e.g. the "
                         "reported M=15 corr_sweep runs)")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--paper-draw", action="store_true", default=True)
    ap.add_argument("--scale", default="perdim", choices=["perdim", "global"])
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = simplex_grid(5)
    torch.manual_seed(0)

    images = {}
    for split in ("train", "val", "test"):
        t = time.time()
        images[split] = load_images(a.data, split, device)
        print(f"[images] {split}: {images[split][0].shape[0]} pairs "
              f"in {time.time() - t:.0f}s", flush=True)

    if a.runs:
        jobs = []
        for spec in a.runs.split(","):
            lab, path = spec.split("=", 1)
            arm, _, sd = lab.rpartition("_s")
            jobs.append((arm or lab, int(sd) if sd.isdigit() else 0, path))
    else:
        jobs = [(arm, seed, os.path.join(a.parts, f"{arm}_s{seed}",
                                         "simclr_simplex_enc_decomp_R"))
                for arm in a.arms.split(",")
                for seed in [int(s) for s in a.seeds.split(",")]]

    all_rows = []
    for arm, seed, part in jobs:
        if not os.path.isdir(part):
            print(f"[skip] {part}", flush=True); continue
        all_rows += run_one(arm, seed, part, images, device, grid, a.out, a)

    if all_rows:
        p = os.path.join(a.out, "kshot_measures.csv")
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
        print(f"wrote {len(all_rows)} rows -> {p}")


if __name__ == "__main__":
    main()
