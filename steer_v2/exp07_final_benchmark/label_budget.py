"""Exp07 follow-up: label-budget curves (k = 1, 5, 10, 25, 50 examples per class, and all).

Same frozen encoders, features, probe and validation-selected C as probe_encoders.py; only the
number of labelled training examples per class changes. Main target U1 from M1; R from M1 and
U2 from M2 are run alongside for reference. Draws are matched across models (same seeds
pick the same training records). Reported on the 3000-record held-out set.

    python steer_v2/exp07_final_benchmark/label_budget.py --data <dataset>
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_encoders import feats, probe, encoders, N_TRAIN, N_TEST, out_dir   # noqa: E402

KS = [1, 5, 10, 25, 50, 0]                                  # 0 = all (240 per class for U1/U2, 160 for R)
DRAWS = {1: 10, 5: 10, 10: 10, 25: 5, 50: 5, 0: 1}
TASKS = [("m1", "U1"), ("m1", "R"), ("m2", "U2")]
ARMS = {"Random AlexNet": [("random", None, s) for s in (42, 43, 44, 45, 46)],
        "SimCLR": [("ckpt", f"icml_outputs/checkpoints/exp07_simclr_s{s}", s) for s in (42, 43, 44)],
        "CLIP": [("ckpt", f"icml_outputs/checkpoints/exp07_clip_s{s}", s) for s in (42, 43, 44)],
        "STEER objective, preference off": [("ckpt", f"icml_outputs/checkpoints/exp07_steer_fixed_s{s}", s)
                                            for s in (42, 43, 44)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    recs = json.load(open(os.path.join(a.data, "metadata.json")))
    held = json.load(open(os.path.join(a.data, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "heldout": held}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    out = out_dir("exp07", "label_budget")
    rows = []
    for arm, runs in ARMS.items():
        for model, ckpt, seed in runs:
            e1, e2 = encoders(SimpleNamespace(model=model, ckpt=ckpt, device=a.device), seed)
            F = {s: {"m1": feats(e1, a.data, rr, "M1_path", a.device), "m2": feats(e2, a.data, rr, "M2_path", a.device)}
                 for s, rr in split.items()}
            for rep, f in TASKS:
                tests = {"heldout": (F["heldout"][rep], lab["heldout"][f])}
                args = (F["train"][rep], lab["train"][f], F["val"][rep], lab["val"][f], tests)
                for k in KS:
                    acc = [probe(*args, k=k, draw=42 + d)["heldout"] if k else probe(*args, k=0, n_cls=99)["heldout"]
                           for d in range(DRAWS[k])]
                    rows.append(dict(arm=arm, seed=seed, rep=rep, factor=f, k=k, acc=float(np.mean(acc)), draws=acc))
                    print(f"{arm[:12]:12s} s{seed} {rep} {f:2s} k={k or 'all':>3}  {np.mean(acc)*100:5.1f}", flush=True)
            json.dump(rows, open(out / "label_budget.json", "w"))
    # table + plot
    lines = ["# Label-budget curves (held-out 3000; mean ± sd over seeds of the mean over draws)", ""]
    fig, axs = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4))
    xs = [k if k else 240 for k in KS]
    for ax, (rep, f) in zip(axs, TASKS):
        lines += [f"## {f} from {rep.upper()}", "",
                  "| Encoder | " + " | ".join(f"k={k or 'all'}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
        for arm in ARMS:
            m, s = [], []
            for k in KS:
                v = [r["acc"] * 100 for r in rows if r["arm"] == arm and r["rep"] == rep and r["factor"] == f and r["k"] == k]
                m.append(np.mean(v)); s.append(np.std(v))
            lines.append(f"| {arm} | " + " | ".join(f"{a_:.1f} ± {b:.1f}" for a_, b in zip(m, s)) + " |")
            ax.errorbar(xs, m, yerr=s, marker="o", capsize=3, label=arm)
        lines.append("")
        ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(k or "all") for k in KS])
        ax.set_xlabel("labelled examples per class"); ax.set_ylabel("held-out accuracy (%)")
        ax.set_title(f"{f} from {rep.upper()}"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "label_budget.png", dpi=120)
    (out / "tables.md").write_text("\n".join(lines))
    print("\n".join(lines)); print("->", out)


if __name__ == "__main__":
    main()
