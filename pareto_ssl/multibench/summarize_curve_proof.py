"""
summarize_curve_proof.py — Display curve_proof.json results in terminal.

Reads curve_proof.json files produced by curve_proof.py (after SLURM jobs finish)
and prints 4 diagnostic tables comparing LoRA-curve (fix3) vs LoRA-linear.

Usage:
  python pareto_ssl/multibench/summarize_curve_proof.py --results_dir $SCRATCH/Output
  python pareto_ssl/multibench/summarize_curve_proof.py --results_dir $SCRATCH/Output --dataset mosi
"""

import argparse
import json
import os
from pathlib import Path


# ── Table helpers ──────────────────────────────────────────────────────────────

def _print_table(headers, rows):
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    def _row(cells):
        return "|" + "|".join(f" {str(c).ljust(w)} " for c, w in zip(cells, widths)) + "|"
    print(sep)
    print(_row(headers))
    print(sep)
    for r in rows:
        print(_row(r))
    print(sep)


def _verdict_icon(verdict: str) -> str:
    if verdict.startswith("✓"):
        return "✓"
    if verdict.startswith("~"):
        return "~"
    return "✗"


# ── Discovery ──────────────────────────────────────────────────────────────────

def _find_curve_proofs(results_dir: str, dataset_filter: str = None):
    found = []
    for root, _, files in os.walk(results_dir):
        for fname in files:
            if fname == "probe_curve_proof.json":
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath) as f:
                        data = json.load(f)
                    ds = data.get("dataset", "?")
                    if dataset_filter and ds.lower() != dataset_filter.lower():
                        continue
                    found.append(data)
                except Exception as e:
                    print(f"  [warn] Could not read {fpath}: {e}")
    return sorted(found, key=lambda d: d.get("dataset", ""))


# ── Display ────────────────────────────────────────────────────────────────────

def _print_sep(char="=", width=68):
    print(char * width)


def summarize_curve_proof(results_dir: str, dataset_filter: str = None):
    runs = _find_curve_proofs(results_dir, dataset_filter)
    if not runs:
        print(f"No curve_proof.json files found under {results_dir}")
        print("Run: bash pareto_ssl/multibench/jeanzay/launch_curve_proof.sh <dataset>")
        return

    print()
    _print_sep()
    print("  CURVE PROOF — LoRA-curve (fix3) vs LoRA-linear")
    print("  4 experiments proving the curve is genuinely learned")
    _print_sep()

    # ── E1: ΔW_M contribution at λ=0.5 ───────────────────────────────────────
    print()
    _print_sep("=")
    print("  E1 — Does ΔW_M add value at λ=0.5?")
    print("  curve forward(h,0.5) [uses M branch]")
    print("  vs normalize(0.5·z_r + 0.5·z_u) [bypasses M branch = what linear gives]")
    _print_sep("=")
    e1_rows = []
    for r in runs:
        e1 = r.get("E1", {})
        ds = r.get("dataset", "?").upper()
        ac = e1.get("acc_curve",   "?")
        ai = e1.get("acc_interp",  "?")
        al = e1.get("acc_linear",  "?")
        dm = e1.get("delta_M_pp",  "?")
        dv = e1.get("delta_vs_linear_pp", "?")
        vd = e1.get("verdict",     "?")
        e1_rows.append([
            ds,
            f"{ac:.2f}%" if isinstance(ac, float) else ac,
            f"{ai:.2f}%" if isinstance(ai, float) else ai,
            f"{al:.2f}%" if isinstance(al, float) else al,
            f"{dm:+.2f}pp" if isinstance(dm, float) else dm,
            f"{dv:+.2f}pp" if isinstance(dv, float) else dv,
            _verdict_icon(vd),
        ])
    _print_table(
        ["Dataset", "curve fwd(h,0.5)", "curve interp", "linear fwd(h,0.5)", "ΔM pp", "Δ vs linear", ""],
        e1_rows,
    )

    # ── E2: ΔW_M norm ─────────────────────────────────────────────────────────
    print()
    _print_sep("=")
    print("  E2 — ΔW_M norm (is the curvature branch active?)")
    print("  ‖ΔW_M‖ as % of ‖ΔW_R − ΔW_U‖  →  >10% = active, <2% = near-zero")
    _print_sep("=")
    e2_rows = []
    for r in runs:
        e2 = r.get("E2", {})
        ds = r.get("dataset", "?").upper()
        nm = e2.get("avg_norm_m",        "?")
        nd = e2.get("avg_norm_diff",      "?")
        pc = e2.get("avg_m_pct_of_diff",  "?")
        vd = e2.get("verdict",            "?")
        # per-layer breakdown
        layers = e2.get("layers", [])
        layer_str = "  ".join(
            f"L{l['layer']}({l['modality'][:1]})={l['norm_m']:.3f}({l['m_pct_of_diff']:.0f}%)"
            for l in layers
        ) if layers else "—"
        e2_rows.append([
            ds,
            f"{nm:.4f}" if isinstance(nm, float) else nm,
            f"{nd:.4f}" if isinstance(nd, float) else nd,
            f"{pc:.1f}%" if isinstance(pc, float) else pc,
            _verdict_icon(vd),
        ])
    _print_table(
        ["Dataset", "avg ‖ΔW_M‖", "avg ‖ΔW_R−ΔW_U‖", "M% of diff", ""],
        e2_rows,
    )
    # per-layer detail
    print()
    print("  Per-layer detail:")
    print(f"  {'Layer':<8} {'Modal':<7} {'‖ΔW_R‖':>9} {'‖ΔW_U‖':>9} {'‖ΔW_R−ΔW_U‖':>14} {'‖ΔW_M‖':>9} {'M%':>7}")
    print(f"  {'-'*57}")
    for r in runs:
        ds = r.get("dataset", "?").upper()
        layers = r.get("E2", {}).get("layers", [])
        if not layers:
            continue
        print(f"  [{ds}]")
        for l in layers:
            print(f"  L{l['layer']:<7} {l['modality']:<7} "
                  f"{l['norm_r']:>9.4f} {l['norm_u']:>9.4f} "
                  f"{l['norm_diff']:>14.4f} {l['norm_m']:>9.4f} "
                  f"{l['m_pct_of_diff']:>6.1f}%")

    # ── E3: Trajectory curvature ───────────────────────────────────────────────
    print()
    _print_sep("=")
    print("  E3 — Is the trajectory non-linear? (CKA-based curvature)")
    print("  deviation = CKA(z0,z0.5) − (1+CKA(z0,z1))/2")
    print("  more negative = z(0.5) farther from z(0) than linear predicts = real curvature")
    print("  curvature gain = linear_deviation − curve_deviation  (positive = curve wins)")
    _print_sep("=")
    e3_rows = []
    for r in runs:
        e3 = r.get("E3", {})
        ds = r.get("dataset", "?").upper()
        cc = e3.get("curve",  {})
        lc = e3.get("linear", {})
        cd = cc.get("deviation_overall", "?")
        ld = lc.get("deviation_overall", "?")
        cg = e3.get("curvature_gain",    "?")
        vd = e3.get("verdict",           "?")
        e3_rows.append([
            ds,
            f"{cd:+.4f}" if isinstance(cd, float) else cd,
            f"{ld:+.4f}" if isinstance(ld, float) else ld,
            f"{cg:+.4f}" if isinstance(cg, float) else cg,
            _verdict_icon(vd),
        ])
    _print_table(
        ["Dataset", "curve deviation", "linear deviation", "curvature gain", ""],
        e3_rows,
    )
    # per-modality breakdown
    print()
    print("  Per-modality:")
    print(f"  {'Dataset':<10} {'Model':<8} {'dev vision':>12} {'dev text':>10} {'CKA(z0,z1)':>12} {'CKA(z0,z0.5)':>14}")
    print(f"  {'-'*70}")
    for r in runs:
        ds = r.get("dataset", "?").upper()
        e3 = r.get("E3", {})
        for label, key in [("curve", "curve"), ("linear", "linear")]:
            d = e3.get(key, {})
            dv = d.get("deviation_vision",   "?")
            dt = d.get("deviation_text",     "?")
            c01 = d.get("cka_z0_z1_overall",  "?")
            c05 = d.get("cka_z0_z05_overall", "?")
            print(f"  {ds:<10} {label:<8} "
                  f"{(f'{dv:+.4f}' if isinstance(dv, float) else dv):>12} "
                  f"{(f'{dt:+.4f}' if isinstance(dt, float) else dt):>10} "
                  f"{(f'{c01:.4f}' if isinstance(c01, float) else c01):>12} "
                  f"{(f'{c05:.4f}' if isinstance(c05, float) else c05):>14}")

    # ── E4: Intermediate λ accuracy ────────────────────────────────────────────
    print()
    _print_sep("=")
    print("  E4 — Accuracy at intermediate λ ∉ {0, 0.1, ..., 1.0}")
    print("  Train LR on val at each λ, evaluate on test.")
    print("  Shows which model is better at values the probe never tuned on.")
    _print_sep("=")
    # header row with λ values from first result
    lams = runs[0].get("E4", {}).get("lams", []) if runs else []
    lam_headers = [f"λ={l:.2f}" for l in lams]
    e4_rows = []
    for r in runs:
        e4 = r.get("E4", {})
        ds = r.get("dataset", "?").upper()
        ca = e4.get("curve_accs",  [])
        la = e4.get("linear_accs", [])
        avg_c = e4.get("avg_curve",     "?")
        avg_l = e4.get("avg_linear",    "?")
        avg_d = e4.get("avg_delta_pp",  "?")
        vd    = e4.get("verdict",       "?")
        # two rows per dataset: curve and linear
        e4_rows.append(
            [ds, "curve"]  + [f"{a:.1f}" for a in ca] +
            [f"{avg_c:.2f}%" if isinstance(avg_c, float) else avg_c, ""]
        )
        e4_rows.append(
            [ds, "linear"] + [f"{a:.1f}" for a in la] +
            [f"{avg_l:.2f}%" if isinstance(avg_l, float) else avg_l,
             f"{avg_d:+.2f}pp {_verdict_icon(vd)}" if isinstance(avg_d, float) else ""]
        )
    _print_table(
        ["Dataset", "Model"] + lam_headers + ["avg", "Δ"],
        e4_rows,
    )

    # ── Overall verdict ────────────────────────────────────────────────────────
    print()
    _print_sep("=")
    print("  OVERALL VERDICT")
    _print_sep("=")
    v_rows = []
    for r in runs:
        ds = r.get("dataset", "?").upper()
        e1v = _verdict_icon(r.get("E1", {}).get("verdict", "?"))
        e2v = _verdict_icon(r.get("E2", {}).get("verdict", "?"))
        e3v = _verdict_icon(r.get("E3", {}).get("verdict", "?"))
        e4v = _verdict_icon(r.get("E4", {}).get("verdict", "?"))
        wins = sum(v == "✓" for v in [e1v, e2v, e3v, e4v])
        overall = "CURVE PROVEN" if wins >= 3 else ("PARTIAL" if wins >= 2 else "INCONCLUSIVE")
        v_rows.append([ds, e1v, e2v, e3v, e4v, f"{wins}/4", overall])
    _print_table(
        ["Dataset", "E1 ΔW_M", "E2 norm", "E3 curv", "E4 interp", "Score", "Conclusion"],
        v_rows,
    )
    print()


def main():
    p = argparse.ArgumentParser(
        description="Summarize curve_proof.json results (LoRA-curve fix3 vs LoRA-linear)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--results_dir", required=True,
                   help="Root directory to scan for curve_proof.json (e.g. $SCRATCH/Output)")
    p.add_argument("--dataset", default=None, choices=["mosi", "humor", "mustard"],
                   help="Filter by dataset")
    args = p.parse_args()
    summarize_curve_proof(args.results_dir, dataset_filter=args.dataset)


if __name__ == "__main__":
    main()
