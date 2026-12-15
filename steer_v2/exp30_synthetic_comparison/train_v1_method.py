"""Exp30 (Phase 2, Setting A = native objectives): train an ORIGINAL ICLR competing method with its ORIGINAL V1
implementation (pareto_ssl.benchmark.train_encoders, read-only, unchanged) on the V2 synthetic benchmark under the STEER V2
data budget. Only two things are substituted, both outside the method code:
  the training dataset   -> the 9,600 V2 training pairs (steer_v2 ExpandedTrain: the 2,400 original + 7,200 extra, same
                            augmentation class TrifeatureTrainDataset as V1 and V2)
  the training sampler   -> 2,400 pairs drawn without replacement per epoch (as every STEER V2 run): 200 epochs x 18
                            batches of 128 = 3,600 optimiser updates
Everything else is the method's own V1 code and defaults (lr 3e-4, batch 128, latent 512, projection 256, AdamW wd 1e-4,
cosine schedule; FactorCL: CLUB critic, lam_club 0.5, gradient clipping 1.0; GMC / CoMM: CoMM MMFusion + 3-layer head).
Methods: simclr_both, clip, gmc, comm, factorcl_heads (one training run serves both FactorCL read-outs: oracle heads and
the single concatenated vector). Checkpoint: <exp30>/checkpoints/<method>_s<seed>/ + manifest.json.

    python3 steer_v2/exp30_synthetic_comparison/train_v1_method.py --method clip --seed 42
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
import common as C                                   # noqa: E402  (puts the V1 root and steer_v2 on sys.path)
import pareto_ssl.benchmark as B                     # noqa: E402
from lib.paths import PHASES                         # noqa: E402
from train import ExpandedTrain                      # noqa: E402

METHODS = ("simclr_both", "clip", "gmc", "comm", "factorcl_heads")
XD = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--samples-per-epoch", type=int, default=2400)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--max-batches", type=int, default=None, help="dry run only")
    a = ap.parse_args()
    out = PHASES["exp30"] / "checkpoints" / f"{a.method}_s{a.seed}"
    os.makedirs(out, exist_ok=True)
    n_upd = [0]
    real_dl = B.DataLoader

    class Budgeted:
        """the V1 code builds DataLoader(TrifeatureTrainDataset(data_dir), batch_size, shuffle=True, ...): swap in the
        9,600-pair dataset with a 2,400-per-epoch sampler; any other loader is untouched."""
        def __init__(self, ds, batch_size, shuffle=False, num_workers=4, pin_memory=True, drop_last=True, **kw):
            if isinstance(ds, ExpandedTrain):
                self.dl = real_dl(ds, batch_size=batch_size, sampler=RandomSampler(ds, replacement=False, num_samples=a.samples_per_epoch),
                                  num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
            else:
                self.dl = real_dl(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last, **kw)
        def __len__(self):
            return len(self.dl) if a.max_batches is None else min(len(self.dl), a.max_batches)
        def __iter__(self):
            for i, b in enumerate(self.dl):
                if a.max_batches is not None and i == a.max_batches:
                    return
                n_upd[0] += 1
                yield b
    B.TrifeatureTrainDataset = lambda data_dir: ExpandedTrain(data_dir, XD)
    B.DataLoader = Budgeted
    t0 = time.time()
    B.train_encoders(a.method, C.DATA, str(out), a.device, a.epochs, 3e-4, 128, 512, 256, seed=a.seed)
    params = {}
    for f in sorted(os.listdir(out)):
        if f.endswith(".pth"):
            sd = torch.load(out / f, map_location="cpu", weights_only=True)
            params[f] = int(sum(v.numel() for v in sd.values()))
    json.dump(dict(method=a.method, seed=a.seed, epochs=a.epochs, samples_per_epoch=a.samples_per_epoch, optimiser_updates=n_upd[0],
                   train_pairs=9600, data=C.DATA, extra=XD, minutes=(time.time() - t0) / 60, params_per_file=params,
                   implementation="pareto_ssl.benchmark.train_encoders (V1, unchanged)", dry_run=a.max_batches is not None),
              open(out / "manifest.json", "w"), indent=1)
    print("->", out, f"{n_upd[0]} updates, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
