#!/usr/bin/env python3
"""STEER mechanism ablation on Trifeature — multi-shot, multi-probe-seed evaluation.

ONE experiment, four arms, already trained (results_ablation_mech, 5 seeds each).
This script only RE-EVALUATES those checkpoints; nothing is retrained, so the
pretrained representation, split, architecture, optimiser, epochs, grid, seeds
and augmentations are identical across arms by construction.

    arm         encoder W(lambda)   loss
    neither     off                 (L_R + L_U1 + L_U2)/3
    loss_only   off                 lam_R L_R + lam_U1 L_U1 + lam_U2 L_U2
    lora_only   on                  (L_R + L_U1 + L_U2)/3
    full        on                  lam-weighted            <- STEER

WHY MULTI-SHOT. The reported protocol is `probe_shots 1`: ONE exemplar per class,
so 10 training points for U1/U2. Worse, `_probe` picks its regularisation
constant on `max(1, n//5)` = 2 validation points at that size. Differences
between arms of 0.03-0.05 are inside that noise, and the exemplar draw was a
hardcoded seed 42 everywhere, so a single lucky draw could decide a comparison.
Here every (k_shot, subsample_seed) is evaluated from the same features.

WHAT IS MEASURED, per arm:
  A. representation quality   R / U1 / U2 accuracy at each shot setting
  B. preference specialisation  all 15 operating points, front diameter,
                                cross-lambda range, argmax lambda per task
  C. robustness               mean +- sd over pretrained seeds, averaged over
                              probe subsampling seeds; paired arm differences

CROSS-LAMBDA RANGE pins the encoder's preference (set_enc_lambda) while the
read-out keeps sweeping, so the probe's input dimensionality is held fixed and
any surviving movement must come from conditioning rather than from the `dim`
read-out slicing different dimensions. It is 0 by construction for the two
lambda-blind arms, which doubles as a harness check.

Usage:
    python3 pareto_ssl/trifeature/ablation_multishot.py
    python3 ... --shots 1 5 10 0 --probe_seeds 0 1 2 3 4
    python3 ... --arms full --seeds 42          # quick smoke test
"""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as B  # noqa: E402

METHOD = "simclr_simplex_enc_decomp_R"
ARMS = ["neither", "loss_only", "lora_only", "full"]
# Pinned encoder preferences for the cross-lambda control. The three vertices
# plus the centroid; `None` is the ordinary matched sweep.
ENC_ROWS = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1 / 3, 1 / 3, 1 / 3)]


def _configs(shots, probe_seeds):
    """k_shot=0 is full data: no subsampling happens, so one seed covers it."""
    out = []
    for k in shots:
        out.extend([(k, 0)] if k == 0 else [(k, sd) for sd in probe_seeds])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts_root", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46],
                    help="PRETRAINED seeds (the trained checkpoints)")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10, 0],
                    help="0 = full-data linear probe")
    ap.add_argument("--probe_seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                    help="exemplar-subsampling seeds, averaged over")
    ap.add_argument("--cross_shots", nargs="+", type=int, default=[10],
                    help="shot settings for the cross-lambda rows. Kept small on "
                         "purpose: full-data fits on 4 extra encoder rows cost "
                         "hours and the range is already stable at 10-shot.")
    ap.add_argument("--data_dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--proj_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--readout", default="dim")
    args = ap.parse_args()

    out_dir = args.out or f"reprobe_{datetime.date.today():%Y%m%d}_ablation_multishot"
    os.makedirs(out_dir, exist_ok=True)
    B.set_readout(args.readout)          # importing callers do not go via main()
    cfgs = _configs(args.shots, args.probe_seeds)
    cross_cfgs = _configs(args.cross_shots, args.probe_seeds)
    print(f"read-out={B.get_readout()}  arms={args.arms}  pretrained seeds={args.seeds}")
    print(f"probe configs ({len(cfgs)}): {cfgs}")
    print(f"cross-lambda configs ({len(cross_cfgs)}): {cross_cfgs}")
    print(f"-> {out_dir}/\n")

    def sweep(enc_dir, configs, k_legacy):
        B.set_probe_configs(configs)
        B.reset_readout_state()
        c = B.probe_lambda_cond(enc_dir=enc_dir, data_dir=args.data_dir,
                                device=args.device, latent_dim=args.latent_dim,
                                batch_size=args.batch_size, k_shot=k_legacy,
                                proj_dim=args.proj_dim, modality=None)
        B.set_probe_configs(None)
        return c

    for arm in args.arms:
        for seed in args.seeds:
            dst = os.path.join(out_dir, f"{arm}_s{seed}.json")
            if os.path.exists(dst):
                print(f"  [{arm} s{seed}] already done — skipping")
                continue
            enc_dir = os.path.join(args.parts_root, f"{arm}_s{seed}", METHOD)
            if not os.path.isdir(enc_dir):
                print(f"  [{arm} s{seed}] no checkpoint at {enc_dir} — skipping")
                continue
            print(f"\n  [{arm} s{seed}] matched sweep, {len(cfgs)} probe configs",
                  flush=True)
            rec = {"arm": arm, "seed": seed, "enc_dir": enc_dir,
                   "readout": args.readout, "configs": cfgs,
                   "cross_configs": cross_cfgs}
            B.set_enc_lambda(None)
            rec["matched"] = sweep(enc_dir, cfgs, k_legacy=1)

            rec["cross"] = {}
            for lam in ENC_ROWS:
                lbl = "(" + ",".join(f"{x:.2f}" for x in lam) + ")"
                print(f"    cross-lambda row enc={lbl}", flush=True)
                B.set_enc_lambda(lam)
                rec["cross"][lbl] = sweep(enc_dir, cross_cfgs, k_legacy=10)
            B.set_enc_lambda(None)

            json.dump(rec, open(dst, "w"), indent=2)
            print(f"  [{arm} s{seed}] wrote {dst}", flush=True)

    print(f"\nDone. Now aggregate:\n"
          f"  python3 pareto_ssl/trifeature/ablation_report.py {out_dir}")


if __name__ == "__main__":
    main()
