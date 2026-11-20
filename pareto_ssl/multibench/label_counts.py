#!/usr/bin/env python
"""Per-split positive/negative counts for every MOSEI multi-task label.

The module docstring quotes pooled positive rates over 23,248 segments, but the
probe operates per split and after _drop_textless, so the rates it actually sees
can differ. This prints what the probe sees.

Run on Jean-Zay (the pickle is not mirrored):
  python pareto_ssl/multibench/label_counts.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pareto_ssl.multibench.benchmark_multibench import _image_root
from pareto_ssl.multibench.mosei_multitask import (
    MoseiMultitask, LABEL_NAMES, USABLE_TASKS, DATASET_NAME,
)

path = _image_root(DATASET_NAME)
splits = ["train", "valid", "test"]
Y = {s: MoseiMultitask(path, s).labels for s in splits}

print(f"\nMOSEI multi-task label counts (after drop-textless), positive = value > 0")
print(f"pickle: {path}\n")
hdr = f"{'label':10s} {'usable':>7s}" + "".join(f"{s + ' n':>9s}{s + ' pos':>9s}{'%':>7s}"
                                               for s in splits) + f"{'TOTAL n':>10s}{'pos':>8s}{'%':>7s}"
print(hdr)
print("-" * len(hdr))
for i, name in enumerate(LABEL_NAMES):
    line = f"{name:10s} {'yes' if name in USABLE_TASKS else 'no':>7s}"
    tot_n = tot_p = 0
    for s in splits:
        y = (Y[s][:, i] > 0).astype(int)
        n, p = len(y), int(y.sum())
        tot_n += n; tot_p += p
        line += f"{n:9d}{p:9d}{100 * p / max(n, 1):7.1f}"
    line += f"{tot_n:10d}{tot_p:8d}{100 * tot_p / max(tot_n, 1):7.1f}"
    print(line)

print(f"\nsegments per split: " + ", ".join(f"{s}={len(Y[s])}" for s in splits)
      + f"  (total {sum(len(Y[s]) for s in splits)})")
print("\nUSABLE_TASKS keeps labels whose pooled positive rate is inside 15-85%;")
print("surprise and fear fall outside and are excluded from every probe.")
