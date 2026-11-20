#!/usr/bin/env python3
"""Achieved LoRA strength per run -- the gate the accuracy table is read behind.

Nominal alpha does NOT pin how loud the preference-conditioned adapters are: the
optimiser shrinks A*B to compensate, so a run launched at twice the alpha can end
up with a SMALLER raw ||AB||. The quantity that matters is

    dW/W = (alpha / r) * ||A_b B_b|| / ||W0||        (b = R or U, per layer)

i.e. how much lambda can move the effective weights relative to the shared base.
A strength sweep whose achieved dW/W does not actually spread tells us nothing
about strength, so read this BEFORE any accuracy comparison: a regime that did not
move dW/W is inert, not evidence.

Works on both trees, which store the conditioned encoder under different names:
    trifeature  <root>/<stage>/_parts/<tag>_<arm>_s<seed>/<method>/lora_enc_{0,1}.pth
    mosei       <root>/<run name>/enc_{v,t}.pth

A lambda-blind arm (neither / loss_only, decomp_R_sites == []) has no adapter
parameters at all and is reported as `blind` -- that is the null control: if a row
labelled blind ever shows a non-zero ratio, the ablation did not take.

    python3 pareto_ssl/ablations/lora_strength_report.py pareto_ssl/results_ablation_lora_strength
    python3 pareto_ssl/ablations/lora_strength_report.py $SCRATCH/Output/multibench/mosei_multitask/approach5/ablation
"""
import argparse
import glob
import json
import os
import sys

import torch

# lambda can be placed at two sites and they are stored under different names, so
# the two are measured separately -- the proj arm's encoder is legitimately silent
# while its HEADS carry the whole preference, and one pooled number would hide that.
ENC_NAMES = ("lora_enc_0.pth", "lora_enc_1.pth", "enc_v.pth", "enc_t.pth")
HEAD_GLOBS = ("proj_*.pth", "lora_proj_*.pth")


def scale_of(meta, site="enc"):
    """alpha/r as the trainers compute it; alpha unset -> 1.0, NOT alpha=r.

    The two sites take their alpha from different flags, and --lora_alpha is the
    fallback for whichever was not given explicitly.
    """
    alpha = meta.get(f"lora_alpha_{'enc' if site == 'enc' else 'head'}")
    if alpha is None:
        alpha = meta.get("lora_alpha")
    rank = meta.get("lora_rank") or 4
    return (float(alpha) / rank) if alpha is not None else 1.0


def ratios(path, scale):
    """Per-layer dW/W for every LoRA layer in one state dict.

    A LoRA layer is a key prefix carrying A_r/B_r (and A_u/B_u) next to
    linear.weight, which is the layout of both LoRADualLayer and LoRATriLayer.
    """
    sd = torch.load(path, map_location="cpu")
    out = []
    for key in sd:
        if not key.endswith(".A_r"):
            continue
        p = key[: -len(".A_r")]
        w = sd.get(f"{p}.linear.weight")
        if w is None:
            continue
        n0 = float(torch.linalg.norm(w))
        if n0 == 0.0:
            continue
        for b in ("r", "u"):
            a, bb = sd.get(f"{p}.A_{b}"), sd.get(f"{p}.B_{b}")
            if a is None or bb is None:
                continue
            out.append(scale * float(torch.linalg.norm(a @ bb)) / n0)
    return out


def find_runs(root):
    """Every directory holding a train_meta.json, with its encoder files."""
    runs = []
    for meta_path in sorted(glob.glob(os.path.join(root, "**", "train_meta.json"),
                                      recursive=True)):
        d = os.path.dirname(meta_path)
        encs = [os.path.join(d, n) for n in ENC_NAMES if os.path.exists(os.path.join(d, n))]
        heads = sorted(f for g in HEAD_GLOBS for f in glob.glob(os.path.join(d, g)))
        runs.append((d, meta_path, encs, heads))
    return runs


def label(run_dir, root):
    """Shortest path fragment that still identifies the run."""
    rel = os.path.relpath(run_dir, root)
    parts = [p for p in rel.split(os.sep) if p not in ("_parts", ".")]
    # trifeature nests <tag>_<arm>_s<seed>/<method>; the method adds nothing here
    if len(parts) > 1 and parts[-1].startswith("simclr"):
        parts = parts[:-1]
    return "/".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="a results tree, or one run directory")
    ap.add_argument("--sort", choices=["name", "strength"], default="name")
    args = ap.parse_args()

    runs = find_runs(args.root)
    if not runs:
        sys.exit(f"no train_meta.json under {args.root}")

    rows = []
    for run_dir, meta_path, encs, heads in runs:
        meta = json.load(open(meta_path))
        sites = meta.get("decomp_R_sites")
        name = label(run_dir, args.root)
        per_site = {}
        for site, files, sc in (("enc", encs, scale_of(meta, "enc")),
                                ("head", heads, scale_of(meta, "head"))):
            vals = []
            for f in files:
                try:
                    vals += ratios(f, sc)
                except Exception as exc:                  # a truncated checkpoint
                    print(f"  ! {name}: {os.path.basename(f)}: {exc}")
            vals.sort()
            per_site[site] = {"n": len(vals), "scale": sc,
                              "med": vals[len(vals) // 2] if vals else 0.0,
                              "max": vals[-1] if vals else 0.0}
        # blind = lambda reaches NEITHER site. decomp_R_sites is authoritative when
        # present ([] is the ablated arm); otherwise fall back to what was measured.
        blind = (sites == []) if sites is not None else not (per_site["enc"]["n"]
                                                             or per_site["head"]["n"])
        rows.append({
            "name": name, "blind": blind, "sites": sites,
            "alpha": meta.get("lora_alpha_enc", meta.get("lora_alpha")),
            "alpha_head": meta.get("lora_alpha_head", meta.get("lora_alpha")),
            "rank": meta.get("lora_rank"), "lm": meta.get("lora_lr_mult"),
            "enc": per_site["enc"], "head": per_site["head"],
            "med": max(per_site["enc"]["med"], per_site["head"]["med"]),
        })

    # MOSEI run names repeat the whole configuration; drop the part they all share
    # so the column stays readable without losing what tells the runs apart.
    if len(rows) > 1:
        pre = os.path.commonprefix([r["name"] for r in rows])
        pre = pre[: pre.rfind("_") + 1] if "_" in pre else ""
        note = ""
        if len(pre) > 8:
            note = f"  (common run-name prefix stripped: {pre})"
            for r in rows:
                r["name"] = r["name"][len(pre):]
    else:
        note = ""

    if args.sort == "strength":
        rows.sort(key=lambda r: r["med"], reverse=True)

    print(f"{args.root}\n{len(rows)} run(s).  dW/W = (alpha/r)*||AB||/||W0||, "
          f"over every LoRA layer x {{R,U}} x both modalities")
    print((note + "\n") if note else "")
    print(f"  {'run':<42}{'alpha':>7}{'r':>4}{'lr_mult':>9}"
          f"{'enc dW/W':>11}{'head dW/W':>11}   sites")
    for r in rows:
        if r["blind"]:
            print(f"  {r['name']:<42}{'-':>7}{'-':>4}{'-':>9}"
                  f"{0.0:>11.4f}{0.0:>11.4f}   [] lambda-blind (null control)")
            continue
        # report the alpha of the site that actually carries lambda, so the proj
        # arm does not read "none" when its heads were launched at an explicit alpha
        a = r["alpha"] if r["enc"]["n"] else r["alpha_head"]
        a = "none" if a is None else f"{a:g}"
        ec = f"{r['enc']['med']:.4f}" if r["enc"]["n"] else "-"
        hc = f"{r['head']['med']:.4f}" if r["head"]["n"] else "-"
        print(f"  {r['name']:<42}{a:>7}{r['rank'] or 0:>4}{r['lm'] or 0:>9g}"
              f"{ec:>11}{hc:>11}   {r['sites']}")

    live = [r for r in rows if not r["blind"]]
    if live:
        lo = min(r["med"] for r in live); hi = max(r["med"] for r in live)
        print(f"\n  achieved dW/W spans {lo:.4f} .. {hi:.4f}  ({hi / max(lo, 1e-12):.2f}x)")
        print("  A sweep that does not spread this did not test strength. Read the")
        print("  accuracy table only for regimes whose dW/W actually moved.")
    nblind = sum(r["blind"] for r in rows)
    if nblind:
        print(f"  {nblind} blind run(s) at exactly 0.0000 -- the ablation took.")


if __name__ == "__main__":
    main()
