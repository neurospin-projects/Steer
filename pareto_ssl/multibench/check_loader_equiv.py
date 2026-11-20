"""Compare the in-repo affect loader against CoMM's reference one, one side per run.

The reported MOSEI numbers were produced through CoMM's `MultiBench` / `MultiBenchSSL`.
The working tree replaced those with `affect_data.AffectDataset` / `AffectSSLDataset` so
the release needs no third-party checkout. Equivalence was checked by READING the two,
which is not the same as running them.

MEMORY: the MOSEI pickle is 3.7 GB and each loader keeps its own copy, so building both
in one process is killed on a login node. Each invocation therefore builds ONE loader.
Run twice against the same cache file:

    python3 pareto_ssl/multibench/check_loader_equiv.py --side ref --cache /tmp/eq.npz
    python3 pareto_ssl/multibench/check_loader_equiv.py --side new --cache /tmp/eq.npz

The first writes the reference arrays, the second compares and prints the verdict.
Exit 0 = equivalent, 1 = a difference, 2 = the two catalogs disagree on the pickle.

Compares, for `--n` samples and `--batches` collated batches:
  * split length, per-sample per-modality tensors, labels, padded batch tensors (exact);
  * SSL augmentation statistics (distributional only -- the two augmenters draw their
    p=0.5 coin flips from different RNG streams, torch vs numpy, so per-sample equality
    is impossible by construction; what must match is the drop rate and the view scale).
"""
import argparse
import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
_PROG = _HERE.parent.parent
sys.path.insert(0, str(_PROG))
sys.path.insert(0, str(_PROG / "CoMM"))

MODALITIES = ("vision", "text")


def _catalog_paths(dataset):
    """Both catalogs' resolved pickle, so a path mismatch is never read as a code bug."""
    import json
    from pareto_ssl.multibench.affect_data import data_path
    cp = os.environ.get("MB_CATALOG") or str(_PROG / "CoMM" / "dataset" / "catalog.json")
    with open(cp) as f:
        ref = json.load(f)[dataset]["path"]
    return cp, ref, data_path(dataset)


def _build(side, dataset, split):
    if side == "ref":
        from dataset.multibench import MultiBench
        return MultiBench(dataset=dataset, split=split,
                          modalities=MODALITIES, task="classification")
    from pareto_ssl.multibench.affect_data import AffectDataset, data_path
    return AffectDataset(data_path(dataset), dataset, split=split,
                         modalities=MODALITIES, task="classification")


def _collate_of(side, ds):
    if side == "ref":
        return ds.collate_fn_affect
    from pareto_ssl.multibench.affect_data import collate_affect
    return collate_affect


def _build_ssl(side, dataset, split):
    if side == "ref":
        from dataset.multibench import MultiBenchSSL
        return MultiBenchSSL(dataset=dataset, split=split, modalities=MODALITIES,
                             task="classification", augmentations="drop+noise")
    from pareto_ssl.multibench.affect_data import AffectSSLDataset, data_path
    return AffectSSLDataset(data_path(dataset), dataset, split=split,
                            modalities=MODALITIES, task="classification",
                            augmentations="drop+noise")


def _aug_stats(ds, trials):
    """Drop rate and view scale of the first augmented view, averaged over samples."""
    zero_rows, scale = [], []
    for k in range(trials):
        views = ds[k % len(ds)]
        m0 = np.asarray(views[0][0], dtype=np.float64)
        zero_rows.append(float((np.abs(m0).sum(axis=1) == 0).mean()))
        scale.append(float(m0.std()))
    return float(np.mean(zero_rows)), float(np.mean(scale))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--side", choices=("ref", "new"), required=True,
                   help="ref = CoMM MultiBench (what the paper ran); new = affect_data")
    p.add_argument("--cache", default="/tmp/loader_equiv_ref.npz")
    p.add_argument("--dataset", default="mosei")
    p.add_argument("--split", default="valid",
                   help="the split probe_fit=valid fits on, i.e. where the numbers come from")
    p.add_argument("--n", type=int, default=400, help="samples compared exactly")
    p.add_argument("--batches", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--aug_trials", type=int, default=600)
    p.add_argument("--skip_ssl", action="store_true")
    args = p.parse_args()

    cp, ref_pkl, new_pkl = _catalog_paths(args.dataset)
    print(f"side={args.side} dataset={args.dataset} split={args.split}")
    print(f"  CoMM catalog ({cp}):\n    {ref_pkl}")
    print(f"  our catalog:\n    {new_pkl}")
    if os.path.realpath(ref_pkl) != os.path.realpath(new_pkl):
        print("\nSTOP: the catalogs point at different files; fix that first.")
        return 2

    ds = _build(args.side, args.dataset, args.split)
    n = len(ds) if args.n <= 0 else min(args.n, len(ds))
    print(f"  len={len(ds)}  comparing {n} samples")

    mods = {m: [] for m in MODALITIES}
    labels = []
    for i in range(n):
        X, y = ds[i]
        for k, m in enumerate(MODALITIES):
            mods[m].append(np.asarray(X[k], dtype=np.float32))
        labels.append(np.asarray(y).reshape(-1))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=_collate_of(args.side, ds))
    batches = []
    for bi, (X, y) in enumerate(loader):
        if bi >= args.batches:
            break
        batches.append([t.numpy() for t in X] + [y.numpy()])

    payload = {"len": np.array([len(ds)]), "n": np.array([n])}
    for m in MODALITIES:
        for i, a in enumerate(mods[m]):
            payload[f"s_{m}_{i}"] = a
    payload["labels"] = np.stack(labels)
    for bi, b in enumerate(batches):
        for ti, t in enumerate(b):
            payload[f"b_{bi}_{ti}"] = t

    if not args.skip_ssl:
        del loader, ds
        gc.collect()
        print(f"  SSL augmentation stats over {args.aug_trials} samples ...")
        ssl = _build_ssl(args.side, args.dataset, args.split)
        z, sc = _aug_stats(ssl, args.aug_trials)
        print(f"    exact-zero row fraction = {z:.4f}   view std = {sc:.4f}")
        payload["aug"] = np.array([z, sc])
        del ssl
        gc.collect()

    if args.side == "ref":
        np.savez_compressed(args.cache, **payload)
        print(f"\nreference written -> {args.cache}")
        print("now run the same command with --side new")
        return 0

    if not os.path.exists(args.cache):
        print(f"\nSTOP: no reference cache at {args.cache}; run --side ref first.")
        return 2
    ref = np.load(args.cache)
    report = []
    if int(ref["len"][0]) != len(payload["len"]) and int(ref["len"][0]) != int(payload["len"][0]):
        report.append(f"split length {int(ref['len'][0])} vs {int(payload['len'][0])}")
    nn = min(int(ref["n"][0]), int(payload["n"][0]))
    for m in MODALITIES:
        for i in range(nn):
            a, b = ref[f"s_{m}_{i}"], payload[f"s_{m}_{i}"]
            if a.shape != b.shape:
                report.append(f"sample {i} {m}: shape {a.shape} vs {b.shape}")
            elif not np.array_equal(a, b):
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                report.append(f"sample {i} {m}: max|d|={d.max():.3e} "
                              f"ndiff={int((d > 0).sum())}/{d.size}")
            if len(report) > 20:
                break
    if not np.array_equal(ref["labels"][:nn], payload["labels"][:nn]):
        bad = int((ref["labels"][:nn] != payload["labels"][:nn]).sum())
        report.append(f"labels differ on {bad}/{nn} samples")
    for bi in range(args.batches):
        for ti in range(len(MODALITIES) + 1):
            k = f"b_{bi}_{ti}"
            if k not in ref or k not in payload:
                continue
            a, b = ref[k], payload[k]
            if a.shape != b.shape:
                report.append(f"batch {bi} tensor {ti}: shape {a.shape} vs {b.shape}")
            elif not np.array_equal(a, b):
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                report.append(f"batch {bi} tensor {ti}: max|d|={d.max():.3e}")
    if "aug" in ref and "aug" in payload:
        (zr, sr), (zn, sn) = ref["aug"], payload["aug"]
        print(f"\n  SSL drop rate : reference={zr:.4f}  new={zn:.4f}")
        print(f"  SSL view std  : reference={sr:.4f}  new={sn:.4f}")
        if abs(zr - zn) > 0.05:
            report.append(f"SSL drop rate {zr:.4f} vs {zn:.4f} (>0.05 apart: check p, "
                          f"frac range, multimodal flag)")
        if sr > 0 and abs(sr - sn) / sr > 0.15:
            report.append(f"SSL view std {sr:.4f} vs {sn:.4f} (>15% apart: check noise std)")

    if report:
        print(f"\nFAIL: {len(report)} difference(s). The loader swap is NOT a no-op, so it "
              f"changes what the model trains and is evaluated on.")
        for line in report[:30]:
            print("  " + line)
        return 1
    print("\nPASS: identical samples, labels and padded batches, and matching SSL "
          "augmentation statistics. The loader swap is safe to train on.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
