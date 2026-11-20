#!/usr/bin/env python3
"""Read out the LoRA RANK sweep: did more adapter capacity buy anything?

    python3 pareto_ssl/ablations/lora_rank_analyze.py \
        pareto_ssl/results_ablation_lora_strength/sweep

THE GATE COMES FIRST. A rank whose achieved conditioning strength did not move is
inert, not evidence: its accuracy row says nothing about capacity. So the first
table is strength, and the accuracy tables below it are only readable for the
ranks whose dW/W actually changed. dW/W here is

    scale * dw_ratio_enc,   scale = alpha_enc / rank

taken from each run's train_meta.json, which the training code writes itself.
`dw_ratio_enc` is stored RAW (the scale is not folded in) -- that is why the scale
is re-applied here. For the independent per-layer recomputation straight from the
checkpoints, run lora_strength_report.py on the same tree.

WHY THE SCALE COLUMN SHOULD BE CONSTANT. The sweep derives alpha_enc = 2*rank so
that alpha/r stays at the reported arm's 2.0 at every rank. If that column is not
flat, the runs mixed capacity with amplification and the sweep is not one-factor.

ARMS. Only `full` is swept. With --ablation neither the encoder is a plain
AlexNetEncoder, no A_r/B_r parameter exists, and rank is a provable no-op, so the
blind baseline is the existing results_ablation_mech/_parts/neither_s*.

STAGES DO NOT MIX. The sweep stage evaluates on VALIDATION, which is what lets
ranks be ranked against each other at all; results_ablation_mech was read off
TEST. A sweep number and a mech number are therefore not comparable, and the
reference for "did rank help" is the in-sweep r=4 row, which reproduces the
reported configuration under the sweep's own protocol. Deltas below are against
that row.
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from pareto_ssl.trifeature.ablation_aggregate import _curve, _metrics, TASKS  # noqa: E402

NICE = {"share": "Shape (R)", "unique1": "Deform (U1)", "unique2": "Texture (U2)"}


def _ms(vals):
    if not vals:
        return None, None, 0
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else None), len(vals)


def _cell(mu, sd, w=9, p=4):
    if mu is None:
        return f"{'--':>{w + 7}}"
    return f"{mu:>{w}.{p}f}+-{sd:<5.{p}f}" if sd is not None else f"{mu:>{w}.{p}f}{'':<7}"


def discover(root):
    """One record per run. The rank is read from train_meta.json, not from the
    directory name: the name is set by the launcher's TAG and could disagree."""
    runs = []
    for meta_path in sorted(glob.glob(os.path.join(root, "**", "train_meta.json"),
                                      recursive=True)):
        with open(meta_path) as f:
            meta = json.load(f)
        part = os.path.dirname(os.path.dirname(meta_path))
        rank = meta.get("lora_rank")
        if rank is None:
            continue
        alpha = meta.get("lora_alpha_enc", meta.get("lora_alpha"))
        raw = meta.get("dw_ratio_enc")
        scale = (float(alpha) / rank) if alpha is not None else 1.0
        rec = {"part": os.path.basename(part), "rank": int(rank),
               "arm": meta.get("ablation", "?"), "seed": meta.get("seed"),
               "alpha": alpha, "scale": scale,
               "lr_mult": meta.get("lora_lr_mult"),
               "dw": (scale * float(raw)) if raw is not None else None,
               "sites": meta.get("decomp_R_sites")}
        got = _curve(part)
        if got is None:
            rec["curve"] = None
        else:
            _, curve = got
            rec["curve"] = curve
            rec["metrics"] = _metrics(curve)
            # Best over the 15 preferences = the value a per-task selection would
            # take. On the sweep stage this is a VALIDATION number.
            rec["best"] = {t: max(curve[t]) for t in TASKS}
            rec["mean"] = {t: st.mean(curve[t]) for t in TASKS}
        runs.append(rec)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="results_ablation_lora_strength/<stage>")
    ap.add_argument("--arm", default="full", help="which ablation arm to tabulate")
    ap.add_argument("--json", help="also write the aggregate here")
    args = ap.parse_args()

    runs = discover(args.root)
    if not runs:
        sys.exit(f"no run with a train_meta.json under {args.root}\n"
                 f"(the sweep writes <root>/_parts/r<R>_<arm>_s<SEED>/<method>/)")

    arms = sorted({r["arm"] for r in runs})
    sel = [r for r in runs if r["arm"] == args.arm]
    print(f"root: {args.root}")
    print(f"runs found: {len(runs)}   arms: {', '.join(arms)}"
          f"   tabulating: {args.arm} ({len(sel)} runs)")
    unfinished = [r for r in sel if r["curve"] is None]
    if unfinished:
        print(f"\n{len(unfinished)} run(s) with no usable results.json "
              f"(still running, or failed):")
        for r in unfinished:
            print(f"  {r['part']}")
    done = [r for r in sel if r["curve"] is not None]
    if not done:
        print("\nNothing finished yet.")
        return

    ranks = sorted({r["rank"] for r in done})
    by = {k: [r for r in done if r["rank"] == k] for k in ranks}

    # Group by the FULL configuration, not by rank. A results tree can hold more
    # than one study -- this one also holds an earlier alpha x lr_mult grid whose
    # runs are all rank 4 -- and keying on rank alone pools them into the rank-4
    # row, which silently mixes three scales and two optimisers into the reference
    # the deltas are measured against.
    def cfg(r):
        return (round(r["scale"], 4), r["lr_mult"])

    fams = {}
    for r in done:
        fams.setdefault(cfg(r), []).append(r)
    # A family is a one-factor rank sweep iff it holds >1 rank at a FIXED scale and
    # optimiser: then rank is the only thing that differs between its rows.
    sweeps = {k: v for k, v in fams.items() if len({x["rank"] for x in v}) > 1}
    singles = {k: v for k, v in fams.items() if k not in sweeps}

    def gate_table(runs, label):
        ranks = sorted({r["rank"] for r in runs})
        print(f"\n  {label}")
        print(f"    {'rank':>5}{'n':>4}{'alpha':>8}{'scale':>8}{'lr_mult':>9}"
              f"{'   achieved dW/W':>20}{'   per-seed':>34}")
        for k in ranks:
            rr = [r for r in runs if r["rank"] == k]
            dws = [r["dw"] for r in rr if r["dw"] is not None]
            mu, sd, _ = _ms(dws)
            al = "/".join(f"{a:g}" for a in sorted({r["alpha"] for r in rr}))
            sc = "/".join(f"{s:g}" for s in sorted({round(r["scale"], 4) for r in rr}))
            lm = "/".join(f"{x:g}" for x in sorted({r["lr_mult"] for r in rr}))
            seeds = "  ".join(f"{d:.2f}" for d in sorted(dws))
            print(f"    {k:>5}{len(rr):>4}{al:>8}{sc:>8}{lm:>9}"
                  f"  {_cell(mu, sd, 7, 3)}{seeds:>26}")
        return ranks

    # ----------------------------------------------------------------- the gate
    print(f"\n{'=' * 78}\nSTRENGTH GATE -- did the manipulation take?\n{'=' * 78}")
    print("  dW/W = (alpha/rank) * dw_ratio_enc from train_meta.json, which stores")
    print("  that ratio RAW. 1.0 means the adapter update is as large as the shared")
    print("  base weight it is added to. The reported arm sits at ~1.6.")
    for k in sorted(sweeps):
        gate_table(sweeps[k], f"ONE-FACTOR RANK SWEEP   scale={k[0]:g} (fixed), "
                              f"lr_mult={k[1]:g} (fixed)")
    for k in sorted(singles):
        gate_table(singles[k], f"not a rank sweep (single rank)   scale={k[0]:g}, "
                               f"lr_mult={k[1]:g}")

    def acc_table(runs, ranks):
        print(f"    {'rank':>5}{'n':>4}  " + "".join(f"{NICE[t]:>18}" for t in TASKS)
              + f"{'task-mean':>18}")
        acc = {}
        for k in ranks:
            rr = [r for r in runs if r["rank"] == k]
            per = {t: [r["best"][t] for r in rr] for t in TASKS}
            tm = [st.mean([r["best"][t] for t in TASKS]) for r in rr]
            acc[k] = {"per_task": per, "task_mean": tm}
            print(f"    {k:>5}{len(rr):>4}  "
                  + "".join(_cell(*_ms(per[t])[:2], 9, 4) + "  " for t in TASKS)
                  + _cell(*_ms(tm)[:2], 9, 4))
        return acc

    def met_table(runs, ranks):
        keys = ["front_diameter", "span_share", "span_unique1", "span_unique2",
                "lstar_dispersion", "n_distinct_lstar"]
        print(f"    {'rank':>5}{'n':>4}  " + "  ".join(f"{k:>16}" for k in keys))
        mets = {}
        for k in ranks:
            rr = [r for r in runs if r["rank"] == k]
            mets[k] = {}
            cells = []
            for key in keys:
                vals = [r["metrics"][key] for r in rr]
                mu, sd, _ = _ms(vals)
                mets[k][key] = vals
                cells.append(f"{mu:>10.4f}+-{sd:<4.3f}" if sd is not None
                             else f"{mu:>16.4f}")
            print(f"    {k:>5}{len(rr):>4}  " + "  ".join(cells))
        return mets

    split = "val" if "sweep" in os.path.basename(os.path.normpath(args.root)) else "?"
    out = {"root": args.root, "arm": args.arm, "split": split, "families": {}}

    for key in sorted(sweeps):
        runs = sweeps[key]
        ranks = sorted({r["rank"] for r in runs})
        print(f"\n{'=' * 78}\nONE-FACTOR RANK SWEEP   scale={key[0]:g}, "
              f"lr_mult={key[1]:g}\n{'=' * 78}")
        dws = {k: _ms([r["dw"] for r in runs if r["rank"] == k])[0] for k in ranks}
        lo, hi = min(dws.values()), max(dws.values())
        print(f"  strength moved {lo:.2f} -> {hi:.2f} ({hi / lo:.1f}x) over rank "
              f"{ranks[0]}..{ranks[-1]}: the manipulation took.\n"
              if hi / lo > 1.5 else
              f"  strength barely moved ({hi / lo:.2f}x): the sweep tested nothing.\n")
        print(f"  ACCURACY -- best over the 15 preferences (split: {split})")
        acc = acc_table(runs, ranks)
        ref = ranks[0]
        print(f"\n  delta vs rank {ref} (the reported configuration under this"
              f" protocol)")
        print(f"    {'rank':>5}  " + "".join(f"{NICE[t]:>14}" for t in TASKS)
              + f"{'task-mean':>14}   seeds improved")
        for k in ranks[1:]:
            row = "".join(f"{_ms(acc[k]['per_task'][t])[0] - _ms(acc[ref]['per_task'][t])[0]:>+14.4f}"
                          for t in TASKS)
            dm = _ms(acc[k]["task_mean"])[0] - _ms(acc[ref]["task_mean"])[0]
            better = sum(1 for v in acc[k]["task_mean"]
                         if v > _ms(acc[ref]["task_mean"])[0])
            print(f"    {k:>5}  {row}{dm:>+14.4f}{better:>13}/"
                  f"{len(acc[k]['task_mean'])}")
        print("    (unpaired: a seed is not the same init across ranks, since the")
        print("     adapter shapes differ -- read the sd, not the sign alone.)")
        print(f"\n  STEERING metrics (definitions from ablation_aggregate.py)")
        mets = met_table(runs, ranks)
        print("\n  The capacity defence of the null predicts front_diameter and")
        print("  lstar_dispersion GROW with rank. Flat or falling rows mean more")
        print("  adapter capacity buys no additional steering.")
        out["families"][f"sweep_scale{key[0]:g}_lm{key[1]:g}"] = {
            "scale": key[0], "lr_mult": key[1], "ranks": ranks,
            "dw": {str(k): [r["dw"] for r in runs if r["rank"] == k] for k in ranks},
            "accuracy": {str(k): acc[k] for k in ranks},
            "metrics": {str(k): mets[k] for k in ranks},
            "parts": {str(k): [r["part"] for r in runs if r["rank"] == k]
                      for k in ranks}}

    if singles:
        print(f"\n{'=' * 78}\nOTHER CONFIGURATIONS IN THIS TREE -- not part of the"
              f" rank sweep\n{'=' * 78}")
        print("  These vary the scale or the optimiser, so they are NOT comparable to")
        print("  the rank rows above and must not be pooled with them.")
        for key in sorted(singles):
            runs = singles[key]
            ranks = sorted({r["rank"] for r in runs})
            print(f"\n  scale={key[0]:g}, lr_mult={key[1]:g}   "
                  f"alpha={'/'.join(f'{a:g}' for a in sorted({r['alpha'] for r in runs}))}"
                  f"   dW/W={_ms([r['dw'] for r in runs])[0]:.2f}")
            acc = acc_table(runs, ranks)
            out["families"][f"other_scale{key[0]:g}_lm{key[1]:g}"] = {
                "scale": key[0], "lr_mult": key[1],
                "dw": [r["dw"] for r in runs],
                "accuracy": {str(k): acc[k] for k in ranks},
                "parts": [r["part"] for r in runs]}

    if args.json:
        json.dump(out, open(args.json, "w"), indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
