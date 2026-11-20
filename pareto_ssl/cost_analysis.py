"""
Training Cost Analysis — Pareto SSL Methods
============================================
Measures the cost of one training STEP (forward + backward + optimizer step,
for one batch) of every method, in FLOPs — using torch.utils.flop_counter.
FlopCounterMode, the same hardware-independent FLOP counter PyTorch itself
uses internally (and that most recent papers/benchmarks report with).

Unlike wall-clock timing, FLOPs don't depend on this specific GPU, on what
else is running on it, or on cuDNN autotuning noise — they count the actual
multiply-accumulate operations (matmul/conv/attention) dispatched by the real
training code path (benchmark.py's train_encoders), so every method-specific
detail (the 5-point LAMBDA_GRID loop, the extra CLUB critic step, MMFusion's
3 masked views, ...) is reflected automatically — nothing is hand-estimated.

How: train_encoders() is called for exactly 1 epoch, with the dataset
truncated to exactly one batch (so the loop body runs exactly once), wrapped
in FlopCounterMode. Elementwise ops (the optimizer step itself, BatchNorm,
activations, ...) aren't FLOP-counted by FlopCounterMode — by convention
(same as PyTorch / most papers), only matmul-like ops (Linear, Conv2d,
attention) count.

Usage
-----
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
python pareto_ssl/cost_analysis.py --data_dir data/trifeatures_corr00 --device cuda

# Only a subset of methods:
python pareto_ssl/cost_analysis.py --methods simclr_single_per_batch simclr_grid_per_batch hyper_lambda
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "CoMM"))

from torch.utils.flop_counter import FlopCounterMode

import pareto_ssl.benchmark as bm
from pareto_ssl.datasets import N_TRAIN


def _forward_passes_per_batch(method: str) -> str:
    """Context only — *why* the FLOP counts differ between methods."""
    if method in ("simclr_grid_per_batch", "hyper_lambda"):
        extra = " + CLUB critic step" if method == "hyper_lambda" else ""
        return f"5x (LAMBDA_GRID){extra}"
    if method in bm.COMM_METHODS:
        return "1x MMFusion (3 masked views)"
    if method in ("factorcl_heads", "factorcl"):
        return "1x encoder+heads + CLUB critic step"
    return "1x encoder+heads"


def profile_method(method: str, data_dir: str, device: str, batch_size: int,
                    latent_dim: int, proj_dim: int, lr: float,
                    encoder_param: str = None) -> dict:
    if method in bm._CHECKPOINT_ALIAS:
        return {"method": method,
                "skipped": f"reuses checkpoints from '{bm._CHECKPOINT_ALIAS[method]}' — no training cost"}

    real_batches_per_epoch = N_TRAIN // batch_size  # drop_last=True in train_encoders' loader

    # Truncate the dataset to exactly one batch so the (epoch=1) call to
    # train_encoders runs its batch loop exactly once.
    orig_dataset_cls = bm.TrifeatureTrainDataset
    bm.TrifeatureTrainDataset = lambda dd, n_train=batch_size: orig_dataset_cls(dd, n_train=n_train)

    extra_kwargs = {} if encoder_param is None else {"encoder_param": encoder_param}

    tmp_dir = tempfile.mkdtemp(prefix=f"flopcheck_{method}_")
    try:
        flop_counter = FlopCounterMode(display=False)
        with flop_counter:
            bm.train_encoders(
                method=method, data_dir=data_dir, out_dir=tmp_dir, device=device,
                epochs=1, lr=lr, batch_size=batch_size,
                latent_dim=latent_dim, proj_dim=proj_dim, **extra_kwargs,
            )
        flops_per_batch = flop_counter.get_total_flops()
        return {
            "method": method,
            "flops_per_batch": flops_per_batch,
            "flops_per_epoch": flops_per_batch * real_batches_per_epoch,
            "forward_passes": _forward_passes_per_batch(method),
        }
    finally:
        bm.TrifeatureTrainDataset = orig_dataset_cls
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _fmt_flops(n: float) -> str:
    for unit, scale in (("PFLOPs", 1e15), ("TFLOPs", 1e12), ("GFLOPs", 1e9), ("MFLOPs", 1e6)):
        if n >= scale:
            return f"{n/scale:.2f} {unit}"
    return f"{n:.0f} FLOPs"


def main():
    parser = argparse.ArgumentParser(description="Measure per-step training FLOPs of each method.")
    parser.add_argument("--data_dir",   default="data/trifeatures_corr00")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=512)
    parser.add_argument("--proj_dim",   type=int, default=256)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--methods",    nargs="+", default=list(bm.METHODS.keys()),
                         choices=list(bm.METHODS.keys()),
                         help="Subset of methods to profile (default: all).")
    parser.add_argument("--epochs_for_100", type=int, default=100,
                         help="Epoch count to extrapolate the total-run FLOPs to.")
    args = parser.parse_args()

    print(f"\nMeasuring training FLOPs for {len(args.methods)} methods "
          f"(1 batch, batch_size={args.batch_size}, forward+backward, via FlopCounterMode)\n")

    rows = []
    for method in args.methods:
        print(f"  -> {method} ...", flush=True)
        rows.append(profile_method(method, args.data_dir, args.device, args.batch_size,
                                    args.latent_dim, args.proj_dim, args.lr))

    W = 104
    print(f"\n{'-'*W}")
    print(f"  {'Method':<24} {'FLOPs/batch':>14} {'FLOPs/epoch':>14} {'FLOPs/100ep':>14}  forward passes/batch")
    print(f"  {'-'*(W-2)}")
    timed = [r for r in rows if "flops_per_batch" in r]
    cheapest = min((r["flops_per_batch"] for r in timed), default=None)
    for r in rows:
        if "skipped" in r:
            print(f"  {r['method']:<24} {'--':>14} {'--':>14} {'--':>14}  {r['skipped']}")
            continue
        flops_100ep = r["flops_per_epoch"] * args.epochs_for_100
        relative = f" ({r['flops_per_batch']/cheapest:.1f}x)" if cheapest else ""
        print(f"  {r['method']:<24} {_fmt_flops(r['flops_per_batch']):>14} "
              f"{_fmt_flops(r['flops_per_epoch']):>14} {_fmt_flops(flops_100ep):>14}  "
              f"{r['forward_passes']}{relative}")
    print(f"{'-'*W}\n")
    print("Note: FLOPs = multiply-accumulate ops in matmul/conv/attention only (FlopCounterMode")
    print("convention — same as PyTorch and most papers). Optimizer step, BatchNorm, activations,")
    print("and normalisation are not FLOP-counted. 'FLOPs/100ep' excludes the one-time post-training")
    print("probing cost (lambda sweep), which is comparatively negligible (no backward pass).\n")


if __name__ == "__main__":
    main()
