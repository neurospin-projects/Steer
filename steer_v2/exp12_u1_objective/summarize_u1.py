"""Exp12: tables from diagnose_u1.py's diagnosis.json (per-arm means over seeds, augmentation geometry, correlations).

    python3 steer_v2/exp12_u1_objective/summarize_u1.py --diag icml_outputs/exp12_u1_objective_diagnosis/<date>_diagnosis
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

ORDER = ["random", "fixed_U2", "fixed_R", "fixed_RU2", "fixed_U1", "fixed_U1U2", "fixed_RU1", "fixed_C", "off", "cond"]
U1_TRAINED = {"fixed_U1", "fixed_U1U2", "fixed_RU1", "fixed_C", "off", "cond"}
NAMES = ["narrow bulge", "narrow dent", "two bulges", "two dents", "bulge + dent", "local ripple", "skewed bulge",
         "flat truncation", "3-4 lobes", "fine ripple"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", required=True)
    a = ap.parse_args()
    D = json.load(open(os.path.join(a.diag, "diagnosis.json")))
    by = defaultdict(list)
    for n, r in D["models"].items():
        by[n.rsplit("_s", 1)[0]].append(r)
    g = lambda rs, *p: [_get(r, p) for r in rs]                     # noqa: E731
    ms = lambda v: f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"   # noqa: E731
    L = ["# EXP12 diagnostic tables — what the M1 encoder learns under the U1 objective", "",
         "Exp08 checkpoints (best) and random AlexNets, M1 encoder output h at each model's own preference (cond at the centroid). "
         "Mean ± seed sd over seeds 42-44. Labels / rendering parameters used for diagnosis only.", "",
         "## Factor accessibility and augmentation robustness (held-out 3000, full-supervision probes, %)", "",
         "| model | U1 clean | U1 on augmented views (clean-fit) | U1 fit+test on augmented | R clean | R on augmented views | R fit+test augmented |",
         "|---|---|---|---|---|---|---|"]
    for k in ORDER:
        rs = by.get(k)
        if not rs:
            continue
        L.append(f"| {k} | " + " | ".join(ms([x * 100 for x in g(rs, *p)]) for p in
                 (("probe_U1", "heldout"), ("probe_U1", "heldout_aug"), ("probe_U1_augfit", "heldout_aug"),
                  ("probe_R", "heldout"), ("probe_R", "heldout_aug"), ("probe_R_augfit", "heldout_aug"))) + " |")
    L += ["", "## The SSL-side picture: M1 instance discrimination on held-out images (two augmented views, batches of 256)", "",
          "| model | NT-Xent on h (t = 0.1; lower = objective better solved) | positive retrieved top-1 | nearest non-positive shares U1 | U1 margin (cos) | R margin (cos) |",
          "|---|---|---|---|---|---|"]
    for k in ORDER:
        rs = by.get(k)
        if rs:
            L.append(f"| {k} | {ms(g(rs, 'instance', 'ntxent'))} | {ms(g(rs, 'instance', 'top1'))} | {ms(g(rs, 'instance', 'nn_U1_purity'))} | "
                     f"{np.mean(g(rs, 'structure', 'U1_margin')):+.3f} | {np.mean(g(rs, 'structure', 'R_margin')):+.3f} |")
    L += ["", "chance for the nearest-neighbour U1 share is 0.10; margins = mean cosine of pairs sharing only that factor minus pairs sharing neither.", "",
          "## What is linearly decodable from h: ridge R² on held-out (fit on train)", "",
          "| model | rotation | area scale | x shift | y shift | deformation position c (sin / cos) | deformation amplitude | handedness |",
          "|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        rs = by.get(k)
        if rs:
            f = lambda q: f"{np.mean(g(rs, 'nuisance_r2', q)):.2f}"        # noqa: E731
            L.append(f"| {k} | {f('nu_rot')} | {f('nu_s')} | {f('nu_tx')} | {f('nu_ty')} | {f('c_sin')} / {f('c_cos')} | {f('a')} | {f('hand')} |")
    # correlations
    pts = [(r["instance"]["ntxent"], r["probe_U1"]["heldout"], n.rsplit("_s", 1)[0]) for n, r in D["models"].items()]
    allr = spearmanr([p[0] for p in pts], [p[1] for p in pts])[0]
    tr = [p for p in pts if p[2] in U1_TRAINED]
    ur = spearmanr([p[0] for p in tr], [p[1] for p in tr])[0]
    L += ["", "## Does a better-solved instance objective mean more U1? (Spearman, per model)", "",
          f"- all {len(pts)} models: ρ(NT-Xent, U1 accuracy) = {allr:+.2f} (negative = lower loss goes with more U1)",
          f"- the {len(tr)} models trained with the U1 objective: ρ = {ur:+.2f}", ""]
    # geometry
    G = D.get("aug_geometry")
    if G:
        L += ["## Augmentation geometry (model-free): how much of the deformation survives RandomResizedCrop(scale 0.5-1)", "",
              "| U1 class | deformation pixels / shape pixels | visible share of the deformation per view (mean) | views with < 50 % visible | positive pairs with both views ≥ 50 % | shape visible per view |",
              "|---|---|---|---|---|---|"]
        rows = defaultdict(list)
        for r in G:
            rows[r["U1"]].append(r)
        for u in sorted(rows):
            rr = rows[u]
            vis = np.array([v for r in rr for v in r["vis"]])
            pair = np.array([min(r["vis"]) >= 0.5 for r in rr])
            L.append(f"| {u} {NAMES[u]} | {np.mean([r['def_share_of_shape'] for r in rr]):.3f} | {vis.mean():.2f} | {(vis < 0.5).mean():.2f} | "
                     f"{pair.mean():.2f} | {np.mean([v for r in rr for v in r['shape_vis']]):.2f} |")
        vis = np.array([v for r in G for v in r["vis"]])
        L.append(f"| all | {np.mean([r['def_share_of_shape'] for r in G]):.3f} | {vis.mean():.2f} | {(vis < 0.5).mean():.2f} | "
                 f"{np.mean([min(r['vis']) >= 0.5 for r in G]):.2f} | {np.mean([v for r in G for v in r['shape_vis']]):.2f} |")
    open(os.path.join(a.diag, "EXP12_tables_u1_objective_diagnosis.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def _get(r, p):
    for k in p:
        r = r[k]
    return r


if __name__ == "__main__":
    main()
