"""
Lambda stability analysis — gate experiment.

Reads probe_validation_cv.json files for all seeds × datasets, then produces:
  1. λ* table: per seed, mean ± std (within-dataset stability)
  2. Kruskal-Wallis test across datasets (between-dataset separation)
  3. Peak prominence table (best vs worst λ, best vs λ=0.5)
  4. Matplotlib figure: λ-accuracy curves, one panel per dataset, one line per seed

Usage:
  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
  python pareto_ssl/multibench/analyze_lambda_stability.py \\
      --probe_dir $SCRATCH/Output/probe/multibench \\
      --ablation fix3 \\
      --out_dir /tmp/lambda_stability

  # On Jean-Zay:
  python pareto_ssl/multibench/analyze_lambda_stability.py \\
      --probe_dir $SCRATCH/Output/probe/multibench \\
      --ablation fix3
"""

import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

_PROG = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROG))

DATASETS   = ["mosi", "humor", "mustard"]
DATASET_LABEL = {"mosi": "MOSI", "humor": "HUMOR", "mustard": "MUStARD"}

# ── File discovery ─────────────────────────────────────────────────────────────

def _branch_of(parts: str) -> str:
    """linear vs curve, same convention as summarize_results.py's _infer_meta."""
    p = parts.lower()
    return "curve" if ("loracurve" in p or "lora_curve" in p) else "linear"


def _find_cv_jsons(probe_dir: str, ablation: str, branch: str = None):
    """Return list of (dataset, seed, branch, data) from probe_validation_cv.json files."""
    # collect with mtime for dedup
    candidates = []  # (dataset, seed, branch, fpath, mtime)
    for root, _, files in os.walk(probe_dir):
        if "probe_validation_cv.json" not in files:
            continue
        parts = Path(root).name
        if ablation and f"_{ablation}_" not in parts and not parts.endswith(f"_{ablation}"):
            continue
        # parse dataset from path
        dataset = None
        for d in DATASETS:
            if f"/{d}/" in root or root.endswith(f"/{d}"):
                dataset = d
                break
        if dataset is None:
            continue
        # parse seed
        seed = None
        for p in parts.split("_"):
            if p.startswith("seed"):
                seed = p.replace("seed", "")
                break
        if seed is None:
            continue
        branch_found = _branch_of(parts)
        if branch and branch != "all" and branch_found != branch:
            continue
        fpath = os.path.join(root, "probe_validation_cv.json")
        candidates.append((dataset, seed, branch_found, fpath, os.path.getmtime(fpath)))

    # deduplicate: keep most recent file per (dataset, seed, branch) — branch is part of
    # the key so a linear and a curve run for the same seed never silently clobber each other.
    best = {}
    for dataset, seed, branch_found, fpath, mtime in candidates:
        key = (dataset, seed, branch_found)
        if key not in best or mtime > best[key][1]:
            best[key] = (fpath, mtime)

    found = []
    branches_seen = set()
    for (dataset, seed, branch_found), (fpath, _) in best.items():
        branches_seen.add(branch_found)
        try:
            with open(fpath) as f:
                data = json.load(f)
            found.append((dataset, seed, branch_found, data))
        except Exception as e:
            print(f"  [warn] {fpath}: {e}")

    if not branch and len(branches_seen) > 1:
        print(f"  [warn] Both branches present ({sorted(branches_seen)}) but --branch not set — "
              f"pass --branch linear or --branch curve to avoid mixing them in one stability report.")
    return found


# ── Table helpers ──────────────────────────────────────────────────────────────

def _col(s, w):
    return str(s).ljust(w)

def _print_table(headers, rows):
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    def _row(cells):
        return "|" + "|".join(f" {str(c).ljust(w)} " for c, w in zip(cells, widths)) + "|"
    print(sep); print(_row(headers)); print(sep)
    for r in rows:
        print(_row(r))
    print(sep)


# ── Main analysis ──────────────────────────────────────────────────────────────

def analyze(probe_dir: str, ablation: str, out_dir: str = None, no_plot: bool = False, dataset_filter: str = None, branch_filter: str = None):
    records = _find_cv_jsons(probe_dir, ablation, branch=branch_filter)
    if dataset_filter:
        records = [(ds, seed, br, data) for ds, seed, br, data in records if ds == dataset_filter]
    if not records:
        print(f"No probe_validation_cv.json files found under {probe_dir} with ablation={ablation}" + (f" dataset={dataset_filter}" if dataset_filter else "") + (f" branch={branch_filter}" if branch_filter else ""))
        return

    branch_label = branch_filter or "/".join(sorted({br for _, _, br, _ in records}))
    print(f"  branch: {branch_label}")

    # Group by dataset → list of (seed, data)
    by_dataset = defaultdict(list)
    for dataset, seed, br, data in sorted(records, key=lambda x: (x[0], x[1])):
        by_dataset[dataset].append((seed, data))

    # ── 1. λ* stability table ─────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  λ* STABILITY TABLE")
    print("="*70)

    lstar_by_dataset = {}
    table_rows = []
    for ds in DATASETS:
        if ds not in by_dataset:
            continue
        entries = by_dataset[ds]
        lstars  = [d.get("best_lambda", float("nan")) for _, d in entries]
        seeds   = [s for s, _ in entries]
        mean_l  = float(np.mean(lstars))
        std_l   = float(np.std(lstars))
        lstar_by_dataset[ds] = lstars
        seed_str = "  ".join(f"s{s}={l:.2f}" for s, l in zip(seeds, lstars))
        stability = "OK (<0.15)" if std_l < 0.15 else "UNSTABLE"
        table_rows.append([DATASET_LABEL[ds], seed_str, f"{mean_l:.3f} ± {std_l:.3f}", stability])

    _print_table(["Dataset", "λ* per seed", "mean ± std", "stability"], table_rows)

    # ── 2. Kruskal-Wallis test ────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  KRUSKAL-WALLIS TEST  (H0: λ* same distribution across datasets)")
    print("="*70)
    ds_present = [ds for ds in DATASETS if ds in lstar_by_dataset and len(lstar_by_dataset[ds]) >= 2]
    if len(ds_present) < 2:
        print("  Not enough datasets/seeds for KW test.")
    else:
        try:
            from scipy.stats import kruskal
            groups = [lstar_by_dataset[ds] for ds in ds_present]
            stat, pval = kruskal(*groups)
            means = [np.mean(lstar_by_dataset[ds]) for ds in ds_present]
            pooled_std = np.std([l for ds in ds_present for l in lstar_by_dataset[ds]])
            effect_size = (max(means) - min(means)) / (pooled_std + 1e-9)
            print(f"  KW statistic = {stat:.3f}   p = {pval:.4f}")
            print(f"  Effect size (range / pooled_std) = {effect_size:.2f}")
            if pval < 0.05:
                print("  ✓ λ* differs significantly across datasets (p < 0.05)")
            else:
                print("  ✗ No significant difference across datasets (p ≥ 0.05)")
            ds_labels = " | ".join(f"{DATASET_LABEL[ds]}: {np.mean(lstar_by_dataset[ds]):.3f}" for ds in ds_present)
            print(f"  Means: {ds_labels}")
        except ImportError:
            print("  scipy not available — skipping KW test")

    # ── 3. Peak prominence table ───────────────────────────────────────────────
    print("\n" + "="*70)
    print("  PEAK PROMINENCE  (val_acc at λ* minus other λ values)")
    print("="*70)
    prom_rows = []
    for ds in DATASETS:
        if ds not in by_dataset:
            continue
        for seed, data in by_dataset[ds]:
            prom_rows.append([
                DATASET_LABEL[ds], f"s{seed}",
                f"{data.get('best_lambda', '?'):.2f}",
                f"{data.get('prominence_vs_worst', '?'):.2f}%",
                f"{data.get('prominence_vs_half',  '?'):.2f}%",
                f"{data.get('test_top1_acc', '?'):.2f}%",
            ])
    _print_table(["Dataset", "Seed", "λ*", "vs worst λ", "vs λ=0.5", "Test acc"], prom_rows)

    # ── 4. Test accuracy at every λ ───────────────────────────────────────────
    print("\n" + "="*70)
    print("  FULL λ-CURVE  (val mean / test acc per seed)")
    print("="*70)
    for ds in DATASETS:
        if ds not in by_dataset:
            continue
        print(f"\n  {DATASET_LABEL[ds]}:")
        for seed, data in by_dataset[ds]:
            lams = data.get("lambdas", [])
            vals = data.get("val_acc_mean_pct", [])
            tests = data.get("test_acc_pct", [])
            lstar = data.get("best_lambda", "?")
            print(f"    seed {seed}  (λ*={lstar:.2f}):")
            curve_str = "  ".join(f"{l:.1f}→{v:.1f}/{t:.1f}" for l, v, t in zip(lams, vals, tests))
            print(f"      λ→val/test: {curve_str}")

    # ── 5. Plot ───────────────────────────────────────────────────────────────
    if no_plot:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ds_list = [ds for ds in DATASETS if ds in by_dataset]
        fig, axes = plt.subplots(1, len(ds_list), figsize=(5 * len(ds_list), 4), sharey=False)
        if len(ds_list) == 1:
            axes = [axes]

        colors = plt.cm.tab10.colors

        for ax, ds in zip(axes, ds_list):
            entries = by_dataset[ds]
            for i, (seed, data) in enumerate(entries):
                lams  = data.get("lambdas", [])
                vals  = data.get("val_acc_mean_pct", [])
                stds  = data.get("val_acc_std_pct",  [])
                lstar = data.get("best_lambda", None)
                c = colors[i % len(colors)]
                ax.plot(lams, vals, marker="o", markersize=4, color=c, label=f"seed {seed}")
                ax.fill_between(lams,
                                [v - s for v, s in zip(vals, stds)],
                                [v + s for v, s in zip(vals, stds)],
                                alpha=0.15, color=c)
                if lstar is not None:
                    idx = lams.index(lstar) if lstar in lams else None
                    if idx is not None:
                        ax.axvline(lstar, color=c, linestyle="--", linewidth=0.8, alpha=0.6)
                        ax.scatter([lstar], [vals[idx]], marker="*", s=120, color=c, zorder=5)
            ax.set_title(DATASET_LABEL[ds], fontsize=13)
            ax.set_xlabel("λ  (0=unique, 1=shared)", fontsize=10)
            ax.set_ylabel("Val accuracy (%)", fontsize=10)
            ax.legend(fontsize=8)
            ax.set_xticks([round(l, 2) for l in (entries[0][1].get("lambdas", []) if entries else [])])
            ax.tick_params(axis="x", labelsize=7)

        fig.suptitle(f"λ-curve stability across seeds  [{ablation}]", fontsize=13, y=1.02)
        fig.tight_layout()

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            fig_path = os.path.join(out_dir, f"lambda_stability_{ablation}.pdf")
            fig.savefig(fig_path, bbox_inches="tight")
            print(f"\n  Figure saved → {fig_path}")
        else:
            fig_path = f"/tmp/lambda_stability_{ablation}.pdf"
            fig.savefig(fig_path, bbox_inches="tight")
            print(f"\n  Figure saved → {fig_path}")

    except ImportError:
        print("\n  matplotlib not available — skipping plot")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="λ* stability analysis across seeds and datasets")
    p.add_argument("--probe_dir", default=None,
                   help="Root probe output dir (default: $SCRATCH/Output/probe/multibench)")
    p.add_argument("--ablation", default="fix3",
                   help="Ablation tag to filter (default: fix3)")
    p.add_argument("--out_dir",  default=None,
                   help="Directory to save figure (default: /tmp)")
    p.add_argument("--no_plot",  action="store_true",
                   help="Skip matplotlib figure")
    p.add_argument("--dataset",  default=None,
                   help="Filter to a single dataset: mosi | humor | mustard")
    p.add_argument("--branch",   default=None, choices=["linear", "curve", "all"],
                   help="Filter to a LoRA branch: linear | curve | all (default: warn if both present)")
    args = p.parse_args()

    if args.probe_dir is None:
        scratch = os.environ.get("SCRATCH")
        if scratch:
            args.probe_dir = os.path.join(scratch, "Output/probe/multibench")
        else:
            print("ERROR: --probe_dir not set and $SCRATCH not defined")
            sys.exit(1)

    analyze(args.probe_dir, args.ablation, args.out_dir, args.no_plot, args.dataset, args.branch)


if __name__ == "__main__":
    main()
