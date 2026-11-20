#!/usr/bin/env python3
"""FIXED-READOUT probe (Trifeature): does encoder conditioning ALONE specialise?

THE QUESTION
------------
Every previous experiment let lambda act in two places at once: inside the
encoder, W(lambda) = W0 + (alpha/r) sum_b lambda_b A_b B_b, and inside the
read-out, which allocates round(lambda_b * d) DIMENSIONS per block. The read-out
channel is near-tautological -- task R scores best when handed the most R
dimensions -- so it masks whatever the encoder is or is not doing.

This script removes the read-out channel entirely:

    z_fixed = normalize([ R ; U1 ; U2 ])        <- lambda does NOT appear

Every preference therefore yields the same 3*proj_dim width with no per-block
weighting, and a fresh probe is fitted at each preference. The ONLY way accuracy
can move across the simplex is through W(lambda). If the conditioned encoder
produces genuine task-specific specialisation, Shape must peak near the R vertex,
Deformation near U1 and Texture near U2. If the curve is flat, or non-flat but
semantically misaligned, then encoder conditioning does not specialise.

WHY THIS IS NOT THE PREVIOUS EXPERIMENT. Delta_enc (crosslambda_figure) measured
the SIZE of the encoder effect at a fixed read-out column. It did not ask whether
that effect points the right way, and it was measured under `dim`, where the
read-out still varied along the other axis. Here the read-out is constant by
construction, so the curve's SHAPE is interpretable on its own.

Implemented with no new probe logic: under readout="none" the ordinary sweep's
single lambda drives only the encoder, so one call to probe_lambda_cond per
checkpoint IS the 15-point fixed-read-out curve. That is 1/15 the cost of a
cross-lambda matrix, which would have 15 identical columns here.

THE CONTROL. `neither` and `loss_only` have lambda-blind encoders AND a lambda-
free read-out, so their curves must be EXACTLY flat (range 0.0). If they are not,
this script is wrong, not the model.

Results go to a dated directory, never into a checkpoint tree.

Usage (needs an env with torch):
    python3 pareto_ssl/ablations/fixed_readout_probe.py
    python3 pareto_ssl/ablations/fixed_readout_probe.py --arms full neither --seeds 42
"""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as B  # noqa: E402

METHOD = "simclr_simplex_enc_decomp_R"
TASKS = ["share", "unique1", "unique2"]
DEFAULT_ARMS = ["neither", "loss_only", "lora_only", "full"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--data_dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--proj_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--k_shot", type=int, default=1)
    # "test" matches the existing cross-lambda matrices, so Delta_enc here is
    # comparable to the reported 4.28. No preference is SELECTED anywhere in this
    # script -- the whole 15-point curve is reported -- so no selection touches test.
    ap.add_argument("--eval_split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_fixed_readout"
    os.makedirs(out_dir, exist_ok=True)

    B.set_readout("none")
    B._EVAL_SPLIT[0] = args.eval_split
    assert B.get_readout() == "none", "readout did not take"
    print(f"read-out: {B.get_readout()}  (lambda-independent: z = [R;U1;U2])")
    print(f"split: {args.eval_split}   data: {args.data_dir}   -> {out_dir}/")

    for arm in args.arms:
        for seed in args.seeds:
            enc_dir = os.path.join(args.parts, f"{arm}_s{seed}", METHOD)
            if not os.path.isdir(enc_dir):
                print(f"  [skip] {arm} s{seed}: {enc_dir} not found")
                continue
            dst = os.path.join(out_dir, f"{arm}_s{seed}.json")
            if os.path.exists(dst):
                print(f"  [have] {arm} s{seed}")
                continue
            B.set_enc_lambda(None)        # the sweep's own lambda drives the encoder
            B.reset_readout_state()
            curve = B.probe_lambda_cond(
                enc_dir=enc_dir, data_dir=args.data_dir, device=args.device,
                latent_dim=args.latent_dim, batch_size=args.batch_size,
                k_shot=args.k_shot, proj_dim=args.proj_dim, modality=None)
            rng = {t: max(curve[t]) - min(curve[t]) for t in TASKS}
            rec = {"arm": arm, "seed": seed, "enc_dir": enc_dir,
                   "readout": "none", "eval_split": args.eval_split,
                   "data_dir": args.data_dir, "k_shot": args.k_shot,
                   "curve": curve, "range": rng}
            json.dump(rec, open(dst, "w"), indent=2)
            flat = "  <- FLAT (expected for a blind arm)" if max(rng.values()) == 0 \
                else ""
            print(f"  {arm:<12} s{seed}  range " +
                  "  ".join(f"{t}={rng[t]:.4f}" for t in TASKS) + flat, flush=True)

    B.set_enc_lambda(None)
    print(f"\nwrote {out_dir}/   analyse with:")
    print(f"  python3 pareto_ssl/ablations/fixed_readout_analyze.py {out_dir}")


if __name__ == "__main__":
    main()
