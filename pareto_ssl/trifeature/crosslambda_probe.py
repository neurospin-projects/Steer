#!/usr/bin/env python3
"""Cross-lambda probe matrix: does the ENCODER's preference do any work?

WHY THIS EXISTS
---------------
The 2026-10-26 mechanism ablation (5 arms x 5 seeds, results_ablation_mech)
came back null: the `neither` arm -- where lambda enters training NOWHERE --
reproduced every headline number. front_diameter 0.6164 +- 0.0599 against
0.6565 +- 0.0675 for `full`; PCG 0.2263 +- 0.0094 against 0.2328 +- 0.0120;
n_distinct_lstar 3/3 in all five seeds of every arm.

The suspected cause is the read-out, not the model. The `dim` read-out hands the
probe round(lambda_b * d) dimensions from block b, so sweeping lambda changes the
probe's INPUT even when the representation is lambda-independent. Task R scores
best where it is given the most R-block dimensions -- which is near-tautological.

That ablation could not separate the two, because a single lambda drove both the
encoder mix and the read-out. This script breaks them apart:

    rows    = lambda given to the ENCODER's LoRA mix   (pinned, via set_enc_lambda)
    columns = lambda given to the READ-OUT             (the usual 15-point sweep)

READING THE MATRIX
------------------
  * Rows identical  -> the encoder's preference does nothing; the read-out
                       generates the entire curve. The ablation's null result
                       is then explained, and the per-task-lambda claim is a
                       read-out artifact.
  * Rows differ     -> conditioning is real and the `dim` read-out was masking
                       it by moving the probe input at the same time.

The sharpest single statistic is DIAGONAL DOMINANCE: at the three simplex
vertices, which appear in both the row set and the 15-point column grid, is
accuracy highest when encoder lambda == read-out lambda? If the encoder is
genuinely steered by lambda, the matched cell must beat the mismatched ones.
`enc_effect / probe_effect` reports the same thing continuously: the spread
along the encoder axis relative to the spread along the read-out axis.

CONTROL ARMS. Pass --arms to add them:
  neither / loss_only   _enc_cond is False, so the override cannot act and every
                        row MUST come out identical. That is a harness check: if
                        those rows differ, this script is wrong, not the model.
  unconditioned_lora    _abl_mix pins the mix at the centroid by construction, so
                        the override is ignored there too, by design.

Results go to a dated directory, never into a checkpoint tree.

Usage (needs an env with torch; ~20-40 min on one GPU for the default grid):
    python3 pareto_ssl/trifeature/crosslambda_probe.py
    python3 pareto_ssl/trifeature/crosslambda_probe.py --arms full lora_only neither
    python3 pareto_ssl/trifeature/crosslambda_probe.py --seeds 42 --device cpu
"""
import argparse
import datetime
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as B  # noqa: E402

METHOD = "simclr_simplex_enc_decomp_R"
TASKS = ["share", "unique1", "unique2"]
# Rows = the lambda pinned into the ENCODER. None = the matched sweep the original
# run did, kept as row 0 so the matrix can be checked against results.json.
#
# `vertices` (4 pinned rows: the three vertices + the centroid) is what the
# diagonal-dominance test needs: does pinning the encoder to vertex t beat the
# mismatched rows at column t? Four points answer that.
#
# `grid` (15 pinned rows = the same side-5 simplex grid used for the columns) is
# what a CORRELATION needs. Pearson over 4 points is dominated by the position of
# single points -- the per-seed rho_U1 over the vertex rows ranged from -0.66 to
# +0.25 -- so the signed value was not reportable. 15 rows fixes that, and makes
# the matrix square: rho along the encoder axis can then be computed at EVERY
# read-out column and averaged, instead of at one arbitrarily pinned column.
# Cost is 15/4 of the vertex run.
_VERTEX_ROWS = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                (1 / 3, 1 / 3, 1 / 3)]


def enc_rows(kind, side=5):
    """Pinned encoder rows, row 0 always the matched (un-pinned) sweep."""
    if kind == "vertices":
        return [None] + _VERTEX_ROWS
    if kind == "grid":
        return [None] + [tuple(p) for p in B.simplex_grid(side)]
    raise ValueError(f"unknown enc_rows {kind!r}; expected 'grid' or 'vertices'")


def _label(lam):
    return "matched" if lam is None else "(" + ",".join(f"{x:.2f}" for x in lam) + ")"


def run_checkpoint(enc_dir, data_dir, device, latent_dim, proj_dim, batch_size,
                   k_shot, rows):
    """One checkpoint -> {row_label: curve}. Columns are the 15-point sweep."""
    out = {}
    for lam_enc in rows:
        B.set_enc_lambda(lam_enc)
        # Clear any fitted dim_pca basis between rows; harmless for `dim`.
        B.reset_readout_state()
        curve = B.probe_lambda_cond(
            enc_dir=enc_dir, data_dir=data_dir, device=device,
            latent_dim=latent_dim, batch_size=batch_size, k_shot=k_shot,
            proj_dim=proj_dim, modality=None,
        )
        out[_label(lam_enc)] = curve
        print(f"      enc_lambda={_label(lam_enc):<16} "
              + "  ".join(f"{t}[min,max]=({min(curve[t]):.3f},{max(curve[t]):.3f})"
                          for t in TASKS), flush=True)
    B.set_enc_lambda(None)   # never leak the override to a later caller
    return out


def analyse(mat, prefs):
    """enc_effect vs probe_effect, and diagonal dominance at the vertices."""
    rows = [r for r in mat if r != "matched"]           # pinned rows only
    res = {}
    for t in TASKS:
        # spread along the ENCODER axis, averaged over read-out lambdas
        per_col = [[mat[r][t][j] for r in rows] for j in range(len(prefs))]
        enc_effect = st.mean(max(c) - min(c) for c in per_col)
        # spread along the READ-OUT axis, averaged over encoder lambdas
        probe_effect = st.mean(max(mat[r][t]) - min(mat[r][t]) for r in rows)
        res[t] = {"enc_effect": enc_effect, "probe_effect": probe_effect,
                  "ratio": (enc_effect / probe_effect) if probe_effect else None}

    # diagonal dominance: at each vertex column, matched row vs mismatched rows
    diag = {}
    for v in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
        lbl = _label(v)
        if lbl not in mat:
            continue
        col = next((j for j, p in enumerate(prefs)
                    if max(abs(a - b) for a, b in zip(p, v)) < 1e-6), None)
        if col is None:
            continue
        others = [r for r in rows if r != lbl]
        diag[lbl] = {t: {"matched": mat[lbl][t][col],
                         "mismatched_mean": st.mean(mat[r][t][col] for r in others),
                         "margin": mat[lbl][t][col] - st.mean(mat[r][t][col] for r in others)}
                     for t in TASKS}
    return {"effects": res, "diagonal": diag}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts_root", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--arms", nargs="+",
                    default=["neither", "loss_only", "lora_only", "full"],
                    help="all four by default, so the alignment table has every row. "
                         "neither/loss_only have _enc_cond=False, so every pinned row "
                         "returns the SAME numbers by construction -- probing them is "
                         "the empirical check of that, not a measurement. Pass only "
                         "`lora_only full` to skip it once established.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--data_dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default=None, help="default reprobe_<today>_crosslambda")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--proj_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--probe_shots", type=int, default=1)
    ap.add_argument("--readout", default="dim",
                    help="the read-out under test. `dim` is the reported one and the "
                         "one suspected of generating the curve on its own.")
    ap.add_argument("--enc_rows", choices=["grid", "vertices"], default="grid",
                    help="pinned encoder lambdas: `grid` = all 15 simplex points "
                         "(needed for a reportable Pearson rho); `vertices` = the 3 "
                         "vertices + centroid (enough for diagonal dominance only)")
    ap.add_argument("--simplex_side", type=int, default=5,
                    help="side of the pinned-row grid; must match the training grid")
    args = ap.parse_args()

    rows = enc_rows(args.enc_rows, args.simplex_side)
    # The 4-row and 15-row matrices are NOT interchangeable, and the resume check
    # below keys only on <arm>_s<seed>.json -- so they must not share a directory,
    # or a 15-row run silently reuses 4-row files.
    tag = "crosslambda" if args.enc_rows == "vertices" else f"crosslambda{len(rows) - 1}"
    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_{tag}"
    os.makedirs(out_dir, exist_ok=True)
    # An importing caller never goes through main(), so the module default ("amp")
    # would silently replace the read-out under test.
    B.set_readout(args.readout)
    print(f"read-out: {B.get_readout()}   data: {args.data_dir}   -> {out_dir}/")
    print(f"pinned encoder rows: {len(rows) - 1} ({args.enc_rows}) "
          f"x 15 read-out columns = {(len(rows) - 1) * 15} cells per checkpoint")

    summary = {}
    for arm in args.arms:
        for seed in args.seeds:
            part = os.path.join(args.parts_root, f"{arm}_s{seed}")
            enc_dir = os.path.join(part, METHOD)
            if not os.path.isdir(enc_dir):
                print(f"  [{arm} s{seed}] no checkpoint at {enc_dir} -- skipping")
                continue
            dst = os.path.join(out_dir, f"{arm}_s{seed}.json")
            mat = None
            if os.path.exists(dst):
                _prev = json.load(open(dst))
                if len(_prev.get("rows", [])) == len(rows):
                    print(f"  [{arm} s{seed}] already done -- reusing {dst}")
                    mat = _prev["matrix"]
                else:
                    print(f"  [{arm} s{seed}] {dst} has {len(_prev.get('rows', []))} "
                          f"rows, need {len(rows)} -- re-probing")
            if mat is None:
                print(f"\n  [{arm} s{seed}] {enc_dir}", flush=True)
                mat = run_checkpoint(enc_dir, args.data_dir, args.device,
                                     args.latent_dim, args.proj_dim,
                                     args.batch_size, args.probe_shots, rows)
                json.dump({"arm": arm, "seed": seed, "enc_dir": enc_dir,
                           "readout": args.readout, "enc_rows": args.enc_rows,
                           "rows": [_label(r) for r in rows],
                           "matrix": mat}, open(dst, "w"), indent=2)
            prefs = mat[_label(rows[1])]["preferences"]
            summary.setdefault(arm, []).append(analyse(mat, prefs))

    if not summary:
        print("\nNothing probed.")
        return

    print("\n=== encoder axis vs read-out axis (mean over seeds) ===")
    print("  enc_effect   = accuracy spread when ONLY the encoder lambda moves")
    print("  probe_effect = accuracy spread when ONLY the read-out lambda moves")
    print(f"\n  {'arm':<14}{'task':<9}{'enc_effect':>12}{'probe_effect':>14}{'ratio':>9}")
    for arm, runs in summary.items():
        for t in TASKS:
            e = [r["effects"][t]["enc_effect"] for r in runs]
            p = [r["effects"][t]["probe_effect"] for r in runs]
            me, mp = st.mean(e), st.mean(p)
            ratio = f"{me / mp:9.3f}" if mp else f"{'n/a':>9}"
            print(f"  {arm:<14}{t:<9}{me:12.4f}{mp:14.4f}{ratio}")

    print("\n=== diagonal dominance: matched encoder lambda minus mismatched mean ===")
    print("  positive => the encoder really is steered to that preference")
    for arm, runs in summary.items():
        for vlbl in runs[0]["diagonal"]:
            for t in TASKS:
                m = [r["diagonal"][vlbl][t]["margin"] for r in runs]
                sd = f"+-{st.stdev(m):.4f}" if len(m) > 1 else ""
                print(f"  {arm:<14}enc={vlbl:<16}{t:<9}{st.mean(m):+.4f}{sd}")

    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"\nwrote {out_dir}/summary.json")


if __name__ == "__main__":
    main()
