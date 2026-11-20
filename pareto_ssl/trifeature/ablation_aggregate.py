#!/usr/bin/env python3
"""Aggregate the STEER mechanism ablation into a 2x2 effect decomposition.

Answers the question "does the gain come from the preference-conditioned LoRA
WEIGHTS or from the preference-weighted LOSS?", and in particular tests the
claim a reviewer challenged:

    "Changing the loss weights alone can still lead to a common compromise
     across preferences."

lambda enters STEER at exactly two places, and run_ablation.slurm varies them
independently:

    (A) the LoRA mix in the encoder, W(lambda) = W0 + (alpha/r) sum_b lambda_b A_b B_b
    (B) the loss weighting, L = lambda_R L_R + lambda_U1 L_U1 + lambda_U2 L_U2

    arm                 (A)          (B)
    neither             off          uniform
    loss_only           off          lambda-weighted
    lora_only           on           uniform
    full                on           lambda-weighted   <- reported STEER
    unconditioned_lora  on, FROZEN   uniform           <- capacity control

METRICS. Every run probes the same 15-point preference grid, giving an accuracy
for each of three tasks (share, unique1, unique2) at each preference.

  span_<task>      max - min of that task's accuracy over the 15 preferences.
                   How much the preference moves that task at all.
  front_diameter   largest pairwise distance between the 15 points in
                   (share, U_avg) space, U_avg = (unique1 + unique2) / 2. A single
                   common compromise means every preference lands in the same
                   place, i.e. diameter -> 0.
  n_distinct_lstar how many DISTINCT preferences the three tasks select as their
                   own argmax. 1 = one compromise serves everything; 3 = each task
                   steers somewhere different, which is the paper's headline claim.
  lstar_dispersion mean pairwise L2 distance between the three tasks' argmax
                   preference vectors on the simplex. The continuous version of
                   the above, so near-ties do not flip a count.

READING THE NULL. `neither` is not a throwaway. With a lambda-blind encoder the
three losses are constant in lambda, so `neither` and `loss_only` are the same
experiment in expectation (see PROOF_loss_weighting_collapses.md) -- yet their
spans will NOT be zero, because the `dim` read-out allocates round(lambda*d)
DIMENSIONS per block and so changes the probe input even when the representation
is lambda-independent. `neither` therefore measures the read-out's own spread.
That is the floor; only the excess over it is evidence of steering.

Usage:
    python3 pareto_ssl/trifeature/ablation_aggregate.py pareto_ssl/results_ablation_mech
    python3 ... --json out.json     also dump the aggregate as JSON
"""
import argparse
import glob
import itertools
import json
import os
import statistics as st

ARMS = ["neither", "loss_only", "lora_only", "full", "unconditioned_lora"]
TASKS = ["share", "unique1", "unique2"]


def _curve(part_dir):
    """Pull the 15-preference curve out of one run's results.json."""
    rp = os.path.join(part_dir, "results.json")
    if not os.path.isfile(rp):
        return None
    with open(rp) as f:
        res = json.load(f)
    # Match on CONTENT, at any depth. The curve is not at the top level: results.json
    # is keyed by method name, and the 15-point sweep lives under
    # res[method]["curve"] alongside "description" / "pareto_metrics" / "readout".
    # Searching only the top level found nothing and every run looked unfinished.
    # Recursing means the layout can gain or lose a level without breaking this.
    def _find(node, path):
        if isinstance(node, dict):
            if "preferences" in node and "share" in node:
                return path, node
            for k, v in node.items():
                hit = _find(v, f"{path}/{k}" if path else str(k))
                if hit:
                    return hit
        return None
    return _find(res, "")


def _metrics(curve):
    prefs = [tuple(p) for p in curve["preferences"]]
    acc = {t: list(curve[t]) for t in TASKS}
    n = len(prefs)
    u_avg = [(acc["unique1"][i] + acc["unique2"][i]) / 2 for i in range(n)]
    pts = [(acc["share"][i], u_avg[i]) for i in range(n)]

    out = {f"span_{t}": max(acc[t]) - min(acc[t]) for t in TASKS}
    out["front_diameter"] = max(
        ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        for a, b in itertools.combinations(pts, 2)) if n > 1 else 0.0

    # each task's own best preference
    lstar = {t: prefs[max(range(n), key=lambda i: acc[t][i])] for t in TASKS}
    out["n_distinct_lstar"] = len(set(lstar.values()))
    pairs = list(itertools.combinations(TASKS, 2))
    out["lstar_dispersion"] = sum(
        sum((lstar[a][k] - lstar[b][k]) ** 2 for k in range(3)) ** 0.5
        for a, b in pairs) / len(pairs)
    out["_lstar"] = {t: list(v) for t, v in lstar.items()}
    out["_n_prefs"] = n
    return out


def _ms(vals):
    """mean, sample sd, n -- sd is None below 2 seeds rather than a fake 0."""
    if not vals:
        return None, None, 0
    return (st.mean(vals), st.stdev(vals) if len(vals) > 1 else None, len(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="results_ablation_mech directory")
    ap.add_argument("--json", help="also write the aggregate here")
    args = ap.parse_args()

    per_arm = {a: [] for a in ARMS}
    missing = []
    for arm in ARMS:
        for part in sorted(glob.glob(os.path.join(args.root, "_parts", f"{arm}_s*"))):
            got = _curve(part)
            if got is None:
                missing.append(part)
                continue
            key, curve = got
            m = _metrics(curve)
            m["_part"] = os.path.basename(part)
            m["_key"] = key
            per_arm[arm].append(m)

    print(f"root: {args.root}")
    if missing:
        print(f"\n{len(missing)} run(s) with no usable results.json (still running, or failed):")
        for p in missing:
            print(f"  {os.path.basename(p)}")

    present = {a: v for a, v in per_arm.items() if v}
    if not present:
        print("\nNothing to aggregate yet.")
        return
    npref = {m["_n_prefs"] for v in present.values() for m in v}
    print(f"\npreference grid points per run: {sorted(npref)}")

    keys = ["front_diameter", "span_share", "span_unique1", "span_unique2",
            "lstar_dispersion", "n_distinct_lstar"]
    print(f"\n{'arm':<20}{'n':>3}  " + "  ".join(f"{k:>16}" for k in keys))
    print("-" * (23 + 18 * len(keys)))
    agg = {}
    for arm in ARMS:
        runs = per_arm[arm]
        if not runs:
            print(f"{arm:<20}{'0':>3}  " + "  ".join(f"{'--':>16}" for _ in keys))
            continue
        agg[arm] = {}
        cells = []
        for k in keys:
            mu, sd, n = _ms([r[k] for r in runs])
            agg[arm][k] = {"mean": mu, "sd": sd, "n": n}
            cells.append(f"{mu:8.4f}+-{sd:<6.4f}" if sd is not None else f"{mu:8.4f}{'':8}")
        print(f"{arm:<20}{len(runs):>3}  " + "  ".join(cells))

    # ── 2x2 decomposition ────────────────────────────────────────────────────
    def mu(arm, k):
        return agg.get(arm, {}).get(k, {}).get("mean")

    print("\n=== 2x2 decomposition ===")
    print("  (A) = preference-conditioned LoRA weights   (B) = preference-weighted loss")
    for k in ["front_diameter", "lstar_dispersion"]:
        n_, lo_, la_, fu_, uc_ = (mu(a, k) for a in
                                  ["neither", "loss_only", "lora_only", "full",
                                   "unconditioned_lora"])
        print(f"\n  {k}")
        if None in (n_, lo_, la_, fu_):
            print("    incomplete -- need neither, loss_only, lora_only and full")
        else:
            main_a = ((la_ - n_) + (fu_ - lo_)) / 2
            main_b = ((lo_ - n_) + (fu_ - la_)) / 2
            inter = (fu_ - la_) - (lo_ - n_)
            print(f"    read-out floor (neither)        {n_:+.4f}")
            print(f"    main effect (A) weights         {main_a:+.4f}")
            print(f"    main effect (B) loss            {main_b:+.4f}")
            print(f"    interaction (A x B)             {inter:+.4f}")
            print(f"    loss alone   (loss_only-neither) {lo_ - n_:+.4f}"
                  "   <- predicted ~0 by the proof")
            print(f"    weights alone (lora_only-neither){la_ - n_:+.4f}")
            print(f"    total        (full-neither)      {fu_ - n_:+.4f}")
        if uc_ is not None and n_ is not None:
            print(f"    capacity only (unconditioned_lora-neither) {uc_ - n_:+.4f}")
            if la_ is not None:
                print(f"    conditioning at matched capacity "
                      f"(lora_only-unconditioned_lora) {la_ - uc_:+.4f}")

    print("\n=== per-task argmax preference, by arm ===")
    for arm in ARMS:
        for r in per_arm[arm]:
            ls = r["_lstar"]
            print(f"  {r['_part']:<26} " + "  ".join(
                f"{t}={tuple(round(x, 2) for x in ls[t])}" for t in TASKS))

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"root": args.root, "aggregate": agg,
                       "runs": {a: per_arm[a] for a in ARMS}}, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
