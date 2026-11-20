"""Auto-discovers every trained checkpoint (prism_neuro_final.pt) under
results/Output_prism_neuro/, builds a descriptive label for each from its own
args.json (scope + whatever hyperparameters differ from baseline), runs
extract_embeddings.py --grid on any checkpoint that doesn't already have a
complete 15-point embeddings_ukb_grid/, then runs eval_downstream.py against
the requested downstream label(s) plus the Champollion/ALMA references.
One command, from raw checkpoints to a full comparison table -- no manual
extraction step, no hand-assembled --prism_dir wall.

Usage:
  python3 run_full_eval.py --label handedness
  python3 run_full_eval.py --label both   # handedness + interruption, one after another
"""
import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = dict(rank_ratio=0.15, beta_club=0.5, alpha_alma=2.0, weight_decay=0.01, grid_spacing=4)


def describe(cfg):
    parts = [cfg["scope"]]
    if cfg.get("rank_ratio") not in (None, BASELINE["rank_ratio"]):
        parts.append(f"rr{cfg['rank_ratio']}")
    if cfg.get("beta_club") not in (None, BASELINE["beta_club"]):
        parts.append(f"club{cfg['beta_club']}")
    if cfg.get("alpha_alma") not in (None, BASELINE["alpha_alma"]):
        parts.append(f"alma_a{cfg['alpha_alma']}")
    if cfg.get("weight_decay") not in (None, BASELINE["weight_decay"]):
        parts.append(f"wd{cfg['weight_decay']}")
    if cfg.get("grid_spacing") not in (None, BASELINE["grid_spacing"]):
        parts.append(f"gs{cfg['grid_spacing']}")
    return "_".join(parts) if len(parts) > 1 else parts[0] + "_base"


def find_checkpoints(output_root):
    """Returns [(label, ckpt_dir, ckpt_path), ...], labels disambiguated by
    relative path if two checkpoints would otherwise collide. Every finished
    checkpoint is included regardless of whether its grid embeddings exist
    yet -- that's ensure_grid_extracted()'s job, not this one's."""
    ckpt_paths = sorted(glob.glob(os.path.join(output_root, "**", "prism_neuro_final.pt"), recursive=True))
    found = []
    for ckpt_path in ckpt_paths:
        ckpt_dir = os.path.dirname(ckpt_path)
        args_path = os.path.join(ckpt_dir, "args.json")
        if not os.path.exists(args_path):
            print(f"[skip] {ckpt_dir}: no args.json next to checkpoint")
            continue
        with open(args_path) as f:
            cfg = json.load(f)
        found.append([describe(cfg), ckpt_dir, ckpt_path])

    by_label = {}
    for entry in found:
        by_label.setdefault(entry[0], []).append(entry)
    for label, entries in by_label.items():
        if len(entries) > 1:
            for entry in entries:
                rel = os.path.relpath(entry[1], output_root)  # e.g. "bottleneck" or "bottleneck/2026-09-05/11-09-44"
                tag = "orig" if os.sep not in rel else rel.split(os.sep, 1)[1].replace(os.sep, "-")
                entry[0] = f"{label}_{tag}"
    return [(e[0], e[1], e[2]) for e in found]


def ensure_grid_extracted(label, ckpt_dir, ckpt_path):
    """Returns the embeddings_ukb_grid path, running extract_embeddings.py
    --grid first if it's missing or incomplete. Returns None on extraction
    failure (that checkpoint is then skipped from evaluation, not fatal to
    the rest)."""
    grid_dir = os.path.join(ckpt_dir, "embeddings_ukb_grid")
    n = len(glob.glob(os.path.join(grid_dir, "*.csv")))
    if n >= 15:
        return grid_dir
    print(f"[extract] {label}: {n}/15 grid CSVs present, running extract_embeddings.py --grid ...", flush=True)
    cmd = [sys.executable, os.path.join(HERE, "extract_embeddings.py"),
           "--ckpt", ckpt_path, "--out_dir", grid_dir, "--grid"]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[extract FAILED] {label}: {e} -- skipping this checkpoint", flush=True)
        return None
    return grid_dir


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--label", choices=["handedness", "interruption", "both"], default="both")
    p.add_argument("--output_root", default=os.path.join(HERE, "results", "Output_prism_neuro"))
    p.add_argument("--reference_dir", default=os.path.join(HERE, "results", "reference_embeddings"))
    p.add_argument("--out_dir", default=os.path.join(HERE, "results"))
    return p.parse_args()


def main():
    args = parse_args()
    checkpoints = find_checkpoints(args.output_root)
    print(f"\ndiscovered {len(checkpoints)} checkpoints:")
    for label, ckpt_dir, _ in checkpoints:
        print(f"  {label}: {ckpt_dir}")

    print("\n--- ensuring every checkpoint has its 15-point grid embeddings ---", flush=True)
    grid_dirs = []
    for label, ckpt_dir, ckpt_path in checkpoints:
        grid_dir = ensure_grid_extracted(label, ckpt_dir, ckpt_path)
        if grid_dir is not None:
            grid_dirs.append((label, grid_dir))
    print(f"--- {len(grid_dirs)}/{len(checkpoints)} checkpoints ready for evaluation ---\n", flush=True)

    labels = ["handedness", "interruption"] if args.label == "both" else [args.label]
    for lab in labels:
        cmd = [
            sys.executable, os.path.join(HERE, "eval_downstream.py"),
            "--label", lab,
            "--csv", f"Champollion_reference={os.path.join(args.reference_dir, 'champollion_reference.csv')}",
            "--csv", f"ALMA_raw_reference={os.path.join(args.reference_dir, 'alma_reference_raw.csv')}",
            "--out_csv", os.path.join(args.out_dir, f"final_{lab}.csv"),
        ]
        for label, grid_dir in grid_dirs:
            cmd += ["--prism_dir", f"{label}={grid_dir}"]
        print(f"\n=== running: {lab} ({len(grid_dirs)} checkpoints x 15 points + references) ===", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
