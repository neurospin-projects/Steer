#!/usr/bin/env python3
"""Encoder-lambda x read-out-lambda heatmaps, and the Delta_enc / Delta_read split.

THE REVIEWER'S OBJECTION
------------------------
"The front could come entirely from the lambda-dependent read-out: under `dim`,
lambda decides how many DIMENSIONS of each block reach the probe, so accuracy
would move with lambda even if the encoder ignored it."

That objection is answered by treating the two lambdas as INDEPENDENT variables
instead of tying them together as the ordinary sweep does:

    lambda_enc   pinned into the encoder's LoRA mix   (rows,    15 values)
    lambda_read  given to the read-out                (columns, 15 values)

and evaluating all 225 combinations. Then:

    Delta_read = mean over ROWS of (max - min along that row)
                 = how much accuracy moves when ONLY the read-out changes
    Delta_enc  = mean over COLUMNS of (max - min down that column)
                 = how much accuracy moves when ONLY the encoder changes

For a lambda-blind encoder every row must be IDENTICAL, so Delta_enc = 0 exactly
while Delta_read stays large -- that is the read-out effect, measured. For a
conditioned encoder Delta_enc > 0 is direct evidence the encoder contributes
beyond dimension allocation. No bespoke scalar is involved: both quantities are
accuracy ranges on the same probe.

Delta_enc = 0 for the lambda-blind arms is not a weakness of the design, it is
the control that proves the harness is measuring what it claims: if the pinning
mechanism leaked, those arms could not come out at exactly zero.

Input: the directory written by crosslambda_probe.py --enc_rows grid
       (15 pinned rows; the 4-row `vertices` output cannot make a heatmap).

Usage:
    python3 pareto_ssl/trifeature/crosslambda_figure.py reprobe_20261102_crosslambda15
"""
import argparse
import glob
import json
import os
import statistics as st

import numpy as np

ARMS = ["neither", "loss_only", "lora_only", "full"]
NICE = {"neither": "Neither", "loss_only": "Loss-only",
        "lora_only": "LoRA-only", "full": "Full STEER"}
TASKS = [("share", "R / Shape"), ("unique1", "U1 / Deformation"),
         ("unique2", "U2 / Texture")]


def _label(lam):
    return "(" + ",".join(f"{x:.2f}" for x in lam) + ")"


def band_order(prefs):
    """Order the 15 preferences into three readable bands: R-dominant, then
    U1-dominant, then U2-dominant, each sorted by its dominant weight.

    The raster order simplex_grid() emits jumps across the triangle between
    consecutive entries, which makes a heatmap look like noise even when it is
    perfectly structured. Banding it puts the three vertices at the ends of
    their own blocks so the diagonal becomes visible.
    """
    def key(i):
        p = prefs[i]
        d = max(range(3), key=lambda k: p[k])
        return (d, -p[d], -p[(d + 1) % 3])
    return sorted(range(len(prefs)), key=key)


def matrix(run, task, order):
    """rows = pinned encoder lambda, cols = read-out lambda, reordered."""
    mat = run["matrix"]
    rows = [r for r in mat if r != "matched"]
    # Rows are labelled by their pinned lambda; put them in the SAME band order as
    # the columns so the diagonal of the heatmap is the matched sweep.
    prefs = mat[rows[0]]["preferences"]
    lab2row = {r: r for r in rows}
    want = [_label(prefs[i]) for i in order]
    missing = [w for w in want if w not in lab2row]
    if missing:
        raise SystemExit(
            f"{run.get('arm')} s{run.get('seed')}: pinned rows do not cover the grid "
            f"({len(rows)} rows). Re-run crosslambda_probe.py with --enc_rows grid; "
            f"missing e.g. {missing[0]}")
    return np.array([[mat[w][task][j] for j in order] for w in want])


def deltas(M):
    """Delta_enc (down columns) and Delta_read (along rows)."""
    d_enc = float(np.mean(M.max(axis=0) - M.min(axis=0)))
    d_read = float(np.mean(M.max(axis=1) - M.min(axis=1)))
    return d_enc, d_read


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="reprobe_<date>_crosslambda15 directory")
    ap.add_argument("--out", default=None, help="figure stem (default <root>/crosslambda)")
    args = ap.parse_args()

    runs = {}
    for f in sorted(glob.glob(os.path.join(args.root, "*_s*.json"))):
        r = json.load(open(f))
        runs.setdefault(r["arm"], []).append(r)
    if not runs:
        raise SystemExit(f"no <arm>_s<seed>.json under {args.root}")

    any_run = next(iter(runs.values()))[0]
    _m = any_run["matrix"]
    prefs = _m[[k for k in _m if k != "matched"][0]]["preferences"]
    order = band_order(prefs)
    n = len(order)
    print(f"root: {args.root}")
    print(f"grid: {n} preferences;  pinned encoder rows: "
          f"{len([k for k in _m if k != 'matched'])}")

    # ── Delta table ──────────────────────────────────────────────────────────
    print("\n" + "=" * 86)
    print("Delta_enc  = accuracy range when ONLY the encoder lambda moves")
    print("Delta_read = accuracy range when ONLY the read-out lambda moves")
    print("  lambda-blind encoder  ->  Delta_enc = 0 exactly (the control)")
    print("  conditioned encoder   ->  Delta_enc > 0 refutes 'read-out only'")
    print("=" * 86)
    agg = {}
    for task, tname in TASKS:
        print(f"\n  {tname}")
        print(f"    {'arm':<12}{'Delta_enc':>20}{'Delta_read':>20}{'enc/read':>11}")
        for arm in ARMS:
            if arm not in runs:
                continue
            de, dr = [], []
            for r in runs[arm]:
                a, b = deltas(matrix(r, task, order))
                de.append(a); dr.append(b)
            rat = st.mean(de) / st.mean(dr) if st.mean(dr) else float("nan")
            sde = f"±{st.stdev(de):.4f}" if len(de) > 1 else ""
            sdr = f"±{st.stdev(dr):.4f}" if len(dr) > 1 else ""
            print(f"    {NICE[arm]:<12}{st.mean(de):>12.5f}{sde:<8}"
                  f"{st.mean(dr):>12.5f}{sdr:<8}{rat:>11.3f}")
            agg.setdefault(arm, {})[task] = {
                "delta_enc_mean": st.mean(de), "delta_enc_per_seed": de,
                "delta_read_mean": st.mean(dr), "delta_read_per_seed": dr,
                "ratio": rat}

    print("\n=== verdict ===")
    for arm in ARMS:
        if arm not in agg:
            continue
        allz = all(v["delta_enc_mean"] == 0.0 for v in agg[arm].values())
        if allz:
            print(f"  {NICE[arm]:<12} Delta_enc = 0.00000 on every task and seed "
                  f"-> the read-out alone produces the whole front")
        else:
            de = st.mean(v["delta_enc_mean"] for v in agg[arm].values())
            dr = st.mean(v["delta_read_mean"] for v in agg[arm].values())
            print(f"  {NICE[arm]:<12} Delta_enc = {de:.5f} vs Delta_read = {dr:.5f} "
                  f"-> the encoder contributes beyond dimension allocation")

    # ── figure ───────────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [a for a in ARMS if a in runs]
    fig, axes = plt.subplots(len(present), 3, figsize=(13.5, 3.5 * len(present)),
                             squeeze=False)
    for ri, arm in enumerate(present):
        for ci, (task, tname) in enumerate(TASKS):
            ax = axes[ri][ci]
            Ms = [matrix(r, task, order) for r in runs[arm]]
            M = np.mean(Ms, axis=0)
            # One colour scale per TASK column, shared across arms, so the arms are
            # visually comparable -- a per-panel scale would make a flat lambda-blind
            # panel look as structured as a conditioned one.
            vlo = min(np.mean([matrix(r, task, order) for r in runs[a]], axis=0).min()
                      for a in present)
            vhi = max(np.mean([matrix(r, task, order) for r in runs[a]], axis=0).max()
                      for a in present)
            im = ax.imshow(M, cmap="viridis", vmin=vlo, vmax=vhi,
                           origin="upper", interpolation="nearest")
            de, dr = deltas(M)
            ax.set_title(f"{NICE[arm]} — {tname}\n"
                         f"$\\Delta_{{enc}}$={de:.4f}  $\\Delta_{{read}}$={dr:.4f}",
                         fontsize=9)
            if ri == len(present) - 1:
                ax.set_xlabel(r"$\lambda_{read}$  (R-band | U1-band | U2-band)",
                              fontsize=8)
            if ci == 0:
                ax.set_ylabel(r"$\lambda_{enc}$", fontsize=9)
            # band boundaries: where the dominant component changes
            doms = [max(range(3), key=lambda k: prefs[i][k]) for i in order]
            for b in range(1, n):
                if doms[b] != doms[b - 1]:
                    ax.axhline(b - 0.5, color="w", lw=0.8)
                    ax.axvline(b - 0.5, color="w", lw=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Encoder-$\\lambda$ (rows) x read-out-$\\lambda$ (columns): "
                 "a flat column means the encoder does nothing", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    stem = args.out or os.path.join(args.root, "crosslambda")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=160, bbox_inches="tight")
    json.dump({"root": args.root, "n_prefs": n, "deltas": agg},
              open(f"{stem}.json", "w"), indent=2)
    print(f"\nwrote {stem}.png|pdf and {stem}.json")


if __name__ == "__main__":
    main()
