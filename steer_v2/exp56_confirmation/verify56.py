"""Exp56: do P, A1 (train50f) and 54E (train54) of one seed see the same images in the same order with the same augmentations? Rebuilds the loader exactly as both trainers do, under different random states of the main process, and compares every tensor of the first batches of three epochs.
    python3 steer_v2/exp56_confirmation/verify56.py --seed 43"""
import argparse
import hashlib
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "steer_exp50"))
import train50c as X                                               # noqa: E402

E = X.E


def stream(seed, noise, epochs=(0, 30, 41), nb=2, workers=20):
    random.seed(noise); np.random.seed(noise); torch.manual_seed(noise); ds = E.MinedViews(X.DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{seed}.npz"))["full"]); gs, gl = torch.Generator(), torch.Generator(); o = []
    dl = DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, num_samples=2400, generator=gs), num_workers=workers, pin_memory=False, drop_last=True, generator=gl)
    for ep in epochs:
        gs.manual_seed(seed * 100000 + 500 + ep); gl.manual_seed(seed * 100000 + 50500 + ep); torch.rand(noise + 1)
        for it, (v1, v2, i, p, xp1, xp2) in enumerate(dl):
            if it == nb:
                break
            o.append([hashlib.sha256(t.numpy().tobytes()).hexdigest()[:12] for t in (i, p, v1[0], v1[1], v2[0], v2[1], xp1, xp2)])
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args(); r = [stream(a.seed, n) for n in (0, 7)]; names = ("samples", "partners", "M1 view a", "M1 view b", "M2 view a", "M2 view b", "partner M1", "partner M2"); same = [all(x[j] == y[j] for x, y in zip(*r)) for j in range(8)]
    print(f"seed {a.seed}: identical in both runs, {len(r[0])} batches:", dict(zip(names, same))); print("VERIFY56", "PASS" if all(same) else "FAIL"); sys.exit(not all(same))
