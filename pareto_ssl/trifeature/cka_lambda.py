#!/usr/bin/env python3
"""Linear CKA between encoder representations at different preferences.

THE CLAIM UNDER TEST
--------------------
"Changing the loss weights alone can still lead to a common compromise across
preferences; we therefore inject lambda directly in the encoder."

The clean way to say that empirically is: does the model produce ONE
representation, or a FAMILY of representations indexed by lambda? Linear CKA
(Kornblith et al. 2019) answers exactly that, and it is a standard metric --
unlike `front_diameter` or `cross-lambda range`, which are bespoke scalars a
referee has no prior for.

    CKA( h(X; lambda_a), h(X; lambda_b) )

  lambda-blind encoder (neither, loss_only): h does not depend on lambda at all,
      so the two arguments are the SAME tensor and CKA == 1.000000 exactly, on
      every pair, in every seed. Not "close to 1" -- exactly 1.
  conditioned encoder (lora_only, full):     CKA < 1, and it should DECREASE as
      the two preferences move apart on the simplex.

WHY h AND NOT z. benchmark.py already has a `cka` mode, but it compares z, after
the read-out. Under the `dim` read-out lambda picks which DIMENSIONS land in z,
so z moves with lambda even for a lambda-blind encoder -- that mode would score
`neither` below 1 for a reason that has nothing to do with its representation,
and the comparison would be worthless here. This script uses mode="cka_h", which
takes h straight out of the encoder (LoRA mix applied, projection heads and
read-out not yet applied).

WHAT IT WRITES. reprobe_<date>_cka/<arm>_s<seed>.json holds the full 15x15 CKA
matrix per modality; summary.json and the printed table hold the aggregate.
Nothing is written into the checkpoint tree.

Re-evaluates existing checkpoints only -- no training. Resumable per checkpoint.

Usage:
    python3 pareto_ssl/trifeature/cka_lambda.py
    python3 pareto_ssl/trifeature/cka_lambda.py --arms lora_only full
"""
import argparse
import datetime
import itertools
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as B  # noqa: E402

METHOD = "simclr_simplex_enc_decomp_R"
ARMS = ["neither", "loss_only", "lora_only", "full"]
NICE = {"neither": "Neither", "loss_only": "Loss-only",
        "lora_only": "LoRA-only", "full": "Full STEER"}


def _l2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def decay(res):
    """Mean CKA in near / mid / far bands of simplex distance.

    The headline number (off-diagonal mean) says whether the representation
    moves at all. This says whether it moves COHERENTLY: a real conditioning
    should decorrelate more as the two preferences get further apart, so
    near > mid > far. Noise would give three equal numbers.
    """
    prefs = res["preferences"]
    n = len(prefs)
    m = [[(res["cka_m1"][i][j] + res["cka_m2"][i][j]) / 2.0 for j in range(n)]
         for i in range(n)]
    pairs = [(_l2(prefs[i], prefs[j]), m[i][j])
             for i, j in itertools.combinations(range(n), 2)]
    pairs.sort()
    k = max(1, len(pairs) // 3)
    bands = [pairs[:k], pairs[k:2 * k], pairs[2 * k:]]
    out = {name: st.mean(v for _, v in band) if band else None
           for name, band in zip(("near", "mid", "far"), bands)}
    # Pearson between distance and CKA. Negative = further apart, less similar,
    # which is the behaviour a steerable encoder should show.
    d = [p[0] for p in pairs]
    c = [p[1] for p in pairs]
    md, mc = st.mean(d), st.mean(c)
    sd = sum((x - md) ** 2 for x in d)
    sc = sum((x - mc) ** 2 for x in c)
    out["rho_dist"] = (sum((x - md) * (y - mc) for x, y in zip(d, c))
                       / (sd * sc) ** 0.5) if sd > 1e-12 and sc > 1e-12 else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts_root", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--data_dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default=None, help="default reprobe_<today>_cka")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--proj_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=128)
    args = ap.parse_args()

    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_cka"
    os.makedirs(out_dir, exist_ok=True)
    # CKA is taken on h, so the read-out never enters -- but probe_lambda_cond
    # still consults the global, and a fitted read-out would try to fit a basis.
    B.set_readout("dim")
    print(f"CKA on encoder h (pre-read-out)   data: {args.data_dir}   -> {out_dir}/")

    per = {}
    for arm in args.arms:
        for seed in args.seeds:
            enc_dir = os.path.join(args.parts_root, f"{arm}_s{seed}", METHOD)
            if not os.path.isdir(enc_dir):
                print(f"  [{arm} s{seed}] no checkpoint at {enc_dir} -- skipping")
                continue
            dst = os.path.join(out_dir, f"{arm}_s{seed}.json")
            res = None
            if os.path.exists(dst):
                res = json.load(open(dst))
                if "cka_blocks" in res:
                    print(f"  [{arm} s{seed}] reusing {dst}")
                else:
                    # written before per-block CKA existed; h-level numbers are
                    # still valid but the block panels would be missing.
                    print(f"  [{arm} s{seed}] {dst} predates per-block CKA -- recomputing")
                    res = None
            if res is None:
                B.set_ablation(arm)
                B.reset_readout_state()
                res = B.probe_lambda_cond(
                    enc_dir=enc_dir, data_dir=args.data_dir, device=args.device,
                    latent_dim=args.latent_dim, batch_size=args.batch_size,
                    proj_dim=args.proj_dim, modality=None, mode="cka_h")
                res["arm"] = arm
                res["seed"] = seed
                json.dump(res, open(dst, "w"), indent=2)
                print(f"  [{arm} s{seed}] enc_cond={res['enc_cond']}  "
                      f"n={res['n_rows']}  off-diag mean CKA={res['offdiag_mean']:.6f}"
                      f"  min={res['offdiag_min']:.6f}", flush=True)
            per.setdefault(arm, []).append(res)

    if not per:
        print("\nNothing computed.")
        return

    print("\n" + "=" * 92)
    print("CKA between encoder representations at different preferences")
    print("  1.000000 exactly  =>  ONE representation; the preference is ignored.")
    print("  < 1               =>  a FAMILY of representations indexed by lambda.")
    print("=" * 92)
    print(f"\n  {'arm':<12}{'off-diag mean':>15}{'min over pairs':>16}"
          f"{'near':>9}{'mid':>9}{'far':>9}{'rho(dist,CKA)':>15}")
    summary = {}
    for arm in ARMS:
        runs = per.get(arm)
        if not runs:
            continue
        om = [r["offdiag_mean"] for r in runs]
        mn = [r["offdiag_min"] for r in runs]
        dec = [decay(r) for r in runs]
        cells = []
        for key in ("near", "mid", "far"):
            v = [d[key] for d in dec if d[key] is not None]
            cells.append(f"{st.mean(v):9.4f}" if v else f"{'--':>9}")
        rv = [d["rho_dist"] for d in dec if d["rho_dist"] is not None]
        rho = f"{st.mean(rv):15.3f}" if rv else f"{'--':>15}"
        sd = f"±{st.stdev(om):.6f}" if len(om) > 1 else ""
        print(f"  {NICE[arm]:<12}{st.mean(om):>15.6f}{st.mean(mn):>16.6f}"
              + "".join(cells) + rho + f"   {sd}")
        summary[arm] = {"n_seeds": len(runs),
                        "offdiag_mean": st.mean(om),
                        "offdiag_sd": st.stdev(om) if len(om) > 1 else None,
                        "offdiag_min": st.mean(mn),
                        "bands": {k: (st.mean([d[k] for d in dec if d[k] is not None])
                                      if any(d[k] is not None for d in dec) else None)
                                  for k in ("near", "mid", "far")},
                        "rho_dist": st.mean(rv) if rv else None,
                        "per_seed_offdiag_mean": om}

    # ── per-block CKA ────────────────────────────────────────────────────────
    BLK = [("share", "R"), ("unique1", "U1"), ("unique2", "U2")]
    print("\n" + "=" * 92)
    print("PER-BLOCK CKA (R / U1 / U2 head outputs, 256-d each, pre-read-out)")
    print("  h averages the effect over 512 dims of which >=504 cannot move (rank-8")
    print("  LoRA), so it understates. The blocks are what the probe actually reads.")
    print("=" * 92)
    print(f"\n  {'arm':<12}" + "".join(f"{'1-CKA ' + s:>14}" for _, s in BLK))
    for arm in ARMS:
        runs = per.get(arm)
        if not runs or "block_offdiag_mean" not in runs[0]:
            continue
        cells = []
        for key, _ in BLK:
            v = [1.0 - r["block_offdiag_mean"][key] for r in runs]
            cells.append(f"{st.mean(v):8.5f}±{st.stdev(v):.5f}" if len(v) > 1
                         else f"{v[0]:14.5f}")
        print(f"  {NICE[arm]:<12}" + "".join(f"{c:>14}" for c in cells))
        summary.setdefault(arm, {})["block_movement"] = {
            key: st.mean([1.0 - r["block_offdiag_mean"][key] for r in runs])
            for key, _ in BLK}

    print("\n  block sensitivity: rho( |delta lambda_c| , 1-CKA of block b ) over all")
    print("  105 preference pairs. The paper's claim predicts the DIAGONAL is largest")
    print("  in each row -- block b moves most when its OWN component changes.")
    print(f"\n  {'arm':<12}{'block':<8}" + "".join(f"{'d'+s:>10}" for _, s in BLK)
          + "   diagonal largest?")
    for arm in ARMS:
        runs = per.get(arm)
        if not runs or "block_sensitivity" not in runs[0]:
            continue
        rows = {}
        for bi, (bkey, bs) in enumerate(BLK):
            cells, vals = [], []
            for ckey, _ in BLK:
                v = [r["block_sensitivity"][bkey][ckey] for r in runs
                     if r["block_sensitivity"][bkey][ckey] is not None]
                vals.append(st.mean(v) if v else None)
                cells.append(f"{st.mean(v):10.3f}" if v else f"{'--':>10}")
            ok = (all(x is not None for x in vals)
                  and max(range(3), key=lambda k: vals[k]) == bi)
            mark = "" if not all(x is not None for x in vals) else (
                "  YES" if ok else "  no")
            print(f"  {NICE[arm] if bi == 0 else '':<12}{bs:<8}" + "".join(cells) + mark)
            rows[bkey] = vals
        summary.setdefault(arm, {})["block_sensitivity"] = rows

    # The decisive statement, in the form that goes in the paper.
    print("\n=== verdict ===")
    for arm in ARMS:
        if arm not in summary:
            continue
        v = summary[arm]["offdiag_mean"]
        exact = all(abs(r["offdiag_min"] - 1.0) < 1e-9 for r in per[arm])
        if exact:
            print(f"  {NICE[arm]:<12} CKA = 1.000000 on EVERY pair and EVERY seed"
                  f"  ->  a single representation (common compromise)")
        else:
            print(f"  {NICE[arm]:<12} CKA = {v:.6f} (min {summary[arm]['offdiag_min']:.6f})"
                  f"  ->  the representation depends on the preference")

    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"\nwrote {out_dir}/summary.json")


if __name__ == "__main__":
    main()
