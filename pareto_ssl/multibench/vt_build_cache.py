#!/usr/bin/env python
"""Vision & Touch -> a single compact .npz the SSL pipeline can train on.

The release is 3001 h5 chunk files / 35 GB. Reading h5 per __getitem__ would dominate
training time, and shipping 35 GB to Jean-Zay to then read 1% of it is wasteful. This
collapses the dataset once into arrays:

    vision  (N, 3, S, S) uint8    RGB, down-sampled from 128x128
    touch   (N, 308)     float32  ee_forces_continuous (50x6) + proprio (8)
    y       (N, 3)       int64    contact / force / flow, each binary
    traj    (N,)         int32    trajectory index -- splits MUST group on this
    split   (N,)         int8     0 train / 1 valid / 2 test, assigned BY TRAJECTORY

TARGETS (all next-step, from the gate in vt_diagnostic.py which found the R/U_V/U_F
structure empirically):

    contact  = contact[t+1].sum() > 0                  shared    (V 86.96 / F 92.35)
    force    = ||ee_forces_continuous[t+1]||           U_touch   (V 0.45  / F 0.79)
    flow     = mean|optical_flow[t+1]|                 U_vision  (V 0.32  / F 0.22)

force and flow are continuous; they are median-split into balanced binary tasks so the
existing classification probe applies unchanged and every task has a 50% floor. The
median is computed on TRAIN trajectories only and stored, so valid/test are thresholded
without peeking.

ee_yaw_next is deliberately absent: the gate measured F = 1.00 with lag-1 autocorrelation
0.931, i.e. proprioception predicting itself one step later. It is one of MultiBench's
two official tasks and it is a trivial read-out.

Usage
  python pareto_ssl/multibench/vt_build_cache.py \
      --data_dir data/multibench/visionandtouch/triangle_real_data \
      --out data/multibench/visionandtouch/vt_cache.npz --chunks_per_traj 8
"""
import argparse
import glob
import os
import re

import h5py
import numpy as np
from tqdm import tqdm


def _traj_id(path):
    return re.sub(r"_\d+_\d+\.h5$", "", os.path.basename(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=64, help="down-sample images to SxS")
    ap.add_argument("--chunks_per_traj", type=int, default=8,
                    help="chunk files per trajectory (~20 exist, 50 steps each)")
    ap.add_argument("--stride", type=int, default=1, help="timestep stride within a chunk")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as Fn

    files = sorted(glob.glob(os.path.join(a.data_dir, "**", "*.h5"), recursive=True))
    if not files:
        raise SystemExit(f"no .h5 under {a.data_dir}")
    groups = {}
    for f_ in files:
        groups.setdefault(_traj_id(f_), []).append(f_)
    tids = sorted(groups)
    print(f"{len(tids)} trajectories / {len(files)} chunk files")

    # split BY TRAJECTORY, 60/20/20 -- the release has train/valid only, so test is ours
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(tids))
    n_tr, n_va = int(0.6 * len(tids)), int(0.2 * len(tids))
    split_of = {}
    for rank, ti in enumerate(perm):
        split_of[tids[ti]] = 0 if rank < n_tr else (1 if rank < n_tr + n_va else 2)
    print(f"split: {sum(v==0 for v in split_of.values())} train / "
          f"{sum(v==1 for v in split_of.values())} valid / "
          f"{sum(v==2 for v in split_of.values())} test trajectories")

    VIS, TOU, RAW, TRAJ, SPL = [], [], [], [], []
    for ti, tid in enumerate(tqdm(tids, desc="trajectories")):
        for path in sorted(groups[tid])[:a.chunks_per_traj]:
            with h5py.File(path, "r") as f:
                n = len(f["contact"]) - 1
                idx = np.arange(0, n, a.stride)
                if len(idx) == 0:
                    continue
                img = np.asarray(f["image"][idx])                       # (k,128,128,3) uint8
                x = torch.from_numpy(img).permute(0, 3, 1, 2).float()
                x = Fn.interpolate(x, size=(a.size, a.size), mode="bilinear",
                                   align_corners=False)
                VIS.append(x.round().clamp(0, 255).to(torch.uint8).numpy())
                frc = np.asarray(f["ee_forces_continuous"][idx]).reshape(len(idx), -1)
                pro = np.asarray(f["proprio"][idx])[:, :8]
                TOU.append(np.concatenate([frc, pro], 1).astype(np.float32))
                nxt = idx + 1
                RAW.append(np.stack([
                    (np.asarray(f["contact"][nxt]).reshape(len(nxt), -1).sum(1) > 0).astype(np.float32),
                    np.linalg.norm(np.asarray(f["ee_forces_continuous"][nxt]).reshape(len(nxt), -1), axis=1),
                    np.abs(np.asarray(f["optical_flow"][nxt])).reshape(len(nxt), -1).mean(1),
                ], 1))
                TRAJ.append(np.full(len(idx), ti, np.int32))
                SPL.append(np.full(len(idx), split_of[tid], np.int8))

    vision = np.concatenate(VIS); touch = np.concatenate(TOU)
    raw = np.concatenate(RAW); traj = np.concatenate(TRAJ); spl = np.concatenate(SPL)

    # median-split force/flow on TRAIN trajectories only
    tr = spl == 0
    thr = np.array([0.5, np.median(raw[tr, 1]), np.median(raw[tr, 2])], np.float64)
    y = np.stack([(raw[:, 0] > 0.5), (raw[:, 1] > thr[1]), (raw[:, 2] > thr[2])], 1).astype(np.int64)

    print(f"\nvision {vision.shape} {vision.dtype} | touch {touch.shape} | y {y.shape}")
    for j, nm in enumerate(("contact", "force", "flow")):
        print(f"  {nm:8s} positive rate  train {y[tr, j].mean():.3f}  "
              f"valid {y[spl==1, j].mean():.3f}  test {y[spl==2, j].mean():.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, vision=vision, touch=touch, y=y, raw=raw, traj=traj,
                        split=spl, thresholds=thr, tasks=np.array(["contact", "force", "flow"]),
                        size=a.size, config=str(vars(a)))
    print(f"\nwrote {a.out}  ({os.path.getsize(a.out)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
