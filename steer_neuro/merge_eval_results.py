"""Combine the per-config eval_downstream.py outputs (one CSV per embedding
config x label, from dispatch_pipeline_jeanzay.py's parallel jobs) into one
final sorted comparison table per label -- run this once squeue shows
everything's finished.

Usage:
  python3 merge_eval_results.py --label both
"""
import argparse
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def merge(label, per_config_dir, out_dir):
    files = sorted(glob.glob(os.path.join(per_config_dir, f"{label}_*.csv")))
    if not files:
        print(f"[{label}] no per-config result files found in {per_config_dir}")
        return
    out = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out_path = os.path.join(out_dir, f"final_{label}.csv")
    out.to_csv(out_path, index=False)

    print(f"\n=== {label}: {len(out)} sources from {len(files)} config files ===")

    def sig(p_bonf):
        return "***" if p_bonf < 0.001 else "**" if p_bonf < 0.01 else "*" if p_bonf < 0.05 else ""

    ordered = out.sort_values("auc_mean", ascending=False)
    headers = ["source", "n", "llr_p", "p_bonf", "pseudo_R2", "AUC", "n_folds"]
    rows = [[
        row["source"],
        str(int(row["n"])),
        f"{row['llr_pvalue']:.2e}",
        f"{row['p_bonf']:.2e}{sig(row['p_bonf'])}",
        f"{row['pseudo_r2']:.4f}",
        f"{row['auc_mean']:.4f} +/- {row['auc_std']:.4f}",
        str(int(row["n_folds"])),
    ] for _, row in ordered.iterrows()]

    # column widths from the actual longest value in each column (header included) --
    # a fixed guess breaks alignment the moment any real value (e.g. a long checkpoint
    # label with its lambda suffix) is wider than the guess.
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
              for i, h in enumerate(headers)]

    def fmt_row(cells):
        return " | ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        )

    print(fmt_row(headers))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(fmt_row(r))
    print(f"\nsaved -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--label", choices=["handedness", "interruption", "both"], default="both")
    p.add_argument("--per_config_dir", default=os.path.join(HERE, "results", "per_config"))
    p.add_argument("--out_dir", default=os.path.join(HERE, "results"))
    return p.parse_args()


def main():
    args = parse_args()
    labels = ["handedness", "interruption"] if args.label == "both" else [args.label]
    for lab in labels:
        merge(lab, args.per_config_dir, args.out_dir)


if __name__ == "__main__":
    main()
