#!/usr/bin/env python
"""
LoRA adapter-vs-base diagnostic — does the shared base W0 dominate the output?

Reads saved projection-head checkpoints (proj_v.pth / proj_t.pth) and reports,
per LoRA layer and aggregated per run:

    rho_R     = ||(alpha/r) * dW_R||_F / ||W0||_F      how loud the R branch is
    rho_U     = ||(alpha/r) * dW_U||_F / ||W0||_F      how loud the U branch is
    rho_cross = <dW_R, dW_U>_F / (||dW_R||_F ||dW_U||_F)
                branch ALIGNMENT in [-1,1] — the decisive one, because z is
                L2-normalised: if both branches point the same way (rho_cross ~ 1)
                the endpoints stay identical no matter how large rho_R/rho_U are.

Interpretation:
    rho_R/rho_U << 1  -> adapters are negligible, W0 dominates  => high CKA expected
    rho_cross  ~  1   -> branches are redundant                 => high CKA expected
    rho_cross  ~  0   -> branches span different subspaces      => low CKA possible

No GPU, no training — pure CPU tensor reads. Run it on the checkpoints you already
have BEFORE spending compute on a freeze/alpha sweep.

Usage:
    # one run
    python pareto_ssl/multibench/lora_norm_diag.py --enc_dir $SCRATCH/Output/multibench/mosei/approach4/<run>

    # every approach-4 run of a dataset (recursive scan)
    python pareto_ssl/multibench/lora_norm_diag.py --scan $SCRATCH/Output/multibench/mosei/approach4

    # alpha is NOT stored in older checkpoints; pass it if the run used one
    python pareto_ssl/multibench/lora_norm_diag.py --scan ... --alpha 8 --rank 4
"""
import argparse
import json
import os

import torch


def _fro(t):
    return float(torch.linalg.norm(t.float()))


def _layer_stats(sd, prefix, scale):
    """Stats for one LoRA layer given its parameter prefix (e.g. 'layer1')."""
    kw = lambda n: f"{prefix}.{n}"
    need = ["linear.weight", "A_r", "B_r", "A_u", "B_u"]
    if not all(kw(n) in sd for n in need):
        return None
    W0 = sd[kw("linear.weight")]
    dW_R = sd[kw("A_r")].float() @ sd[kw("B_r")].float()
    dW_U = sd[kw("A_u")].float() @ sd[kw("B_u")].float()
    nW0, nR, nU = _fro(W0), _fro(dW_R), _fro(dW_U)
    cross = float((dW_R * dW_U).sum()) / (nR * nU) if nR > 1e-12 and nU > 1e-12 else float("nan")
    out = {
        "rho_R": scale * nR / nW0 if nW0 else float("nan"),
        "rho_U": scale * nU / nW0 if nW0 else float("nan"),
        "rho_cross": cross,
        "norm_W0": nW0,
    }
    if kw("A_m") in sd:  # 3-branch (curve) runs
        dW_M = sd[kw("A_m")].float() @ sd[kw("B_m")].float()
        out["rho_M"] = scale * _fro(dW_M) / nW0 if nW0 else float("nan")
    return out


def _fourhead_stats(enc_dir, quiet=False):
    """Approach-2 four-head runs (film=none / palora_proj): there are no LoRA
    branches, so the analogue of rho_cross is the ALIGNMENT between the separate
    R-head and U-head weight matrices, layer by layer:

        rho_cross = <W_R, W_U>_F / (||W_R||_F ||W_U||_F)
        rho_ratio = ||W_U||_F / ||W_R||_F

    Heads are independently initialised, so rho_cross ~ 0 at init. If it grows
    during training the two heads have converged to similar functions (entangled);
    if it stays near 0 they learned genuinely different maps.
    """
    rows = []
    for mod, (fr, fu) in {"v": ("proj_v_r.pth", "proj_v_u.pth"),
                          "t": ("proj_t_r.pth", "proj_t_u.pth")}.items():
        pr, pu = os.path.join(enc_dir, fr), os.path.join(enc_dir, fu)
        if not (os.path.exists(pr) and os.path.exists(pu)):
            continue
        sr = torch.load(pr, map_location="cpu", weights_only=True)
        su = torch.load(pu, map_location="cpu", weights_only=True)
        for k in sorted(sr):
            if not k.endswith("weight") or k not in su:
                continue
            WR, WU = sr[k].float(), su[k].float()
            if WR.ndim < 2 or WR.shape != WU.shape:
                continue
            nR, nU = _fro(WR), _fro(WU)
            if nR < 1e-12 or nU < 1e-12:
                continue
            rows.append((mod, k, float((WR * WU).sum()) / (nR * nU), nU / nR))
    if not rows:
        return None
    agg = {"rho_cross": sum(r[2] for r in rows) / len(rows),
           "rho_ratio": sum(r[3] for r in rows) / len(rows),
           "n_layers": len(rows), "kind": "four_head"}
    if not quiet:
        print(f"\n  {os.path.basename(enc_dir)}   [four-head]")
        print(f"    {'mod':4s} {'layer':16s} {'rho_cross':>10s} {'|WU|/|WR|':>10s}")
        for m, k, c, r in rows:
            print(f"    {m:4s} {k[:16]:16s} {c:10.4f} {r:10.4f}")
        print(f"    {'MEAN':21s} {agg['rho_cross']:10.4f} {agg['rho_ratio']:10.4f}")
    return agg


def analyse(enc_dir, alpha=None, rank=4, quiet=False):
    # four-head (approach 1/2) runs have no proj_v.pth — handle them separately
    if not os.path.exists(os.path.join(enc_dir, "proj_v.pth")):
        return _fourhead_stats(enc_dir, quiet=quiet)
    """Aggregate over both modality heads and all LoRA layers of one run."""
    meta_p = os.path.join(enc_dir, "train_meta.json")
    meta = {}
    if os.path.exists(meta_p):
        try:
            with open(meta_p) as f:
                meta = json.load(f)
        except Exception:
            pass
    a = alpha if alpha is not None else meta.get("lora_alpha")
    r = meta.get("lora_rank", rank)
    # alpha=None in the checkpoint means the run used scale 1.0 (base runs)
    scale = (a / r) if a else 1.0

    rows = []
    for head in ("proj_v.pth", "proj_t.pth"):
        p = os.path.join(enc_dir, head)
        if not os.path.exists(p):
            continue
        sd = torch.load(p, map_location="cpu", weights_only=True)
        prefixes = sorted({k.rsplit(".", 1)[0].replace(".linear", "").replace(".A_r", "")
                           for k in sd if k.endswith("A_r")})
        prefixes = sorted({k[: k.rindex(".A_r")] for k in sd if k.endswith(".A_r")})
        for pre in prefixes:
            st = _layer_stats(sd, pre, scale)
            if st:
                rows.append((head.replace(".pth", ""), pre, st))
    if not rows:
        return None

    agg = {k: sum(r[2][k] for r in rows) / len(rows)
           for k in ("rho_R", "rho_U", "rho_cross")}
    agg["scale"] = scale
    agg["n_layers"] = len(rows)
    if not quiet:
        print(f"\n  {os.path.basename(enc_dir)}   (alpha/r = {scale:g})")
        print(f"    {'head':7s} {'layer':8s} {'rho_R':>8s} {'rho_U':>8s} {'rho_cross':>10s}")
        for h, pre, st in rows:
            print(f"    {h:7s} {pre:8s} {st['rho_R']:8.4f} {st['rho_U']:8.4f} {st['rho_cross']:10.4f}")
        print(f"    {'MEAN':16s} {agg['rho_R']:8.4f} {agg['rho_U']:8.4f} {agg['rho_cross']:10.4f}")
    return agg


def _cka_of(enc_dir, probe_root=None):
    """Best-effort: find the matching probe_cka.json so rho can be compared to CKA."""
    name = os.path.basename(enc_dir)
    root = probe_root or enc_dir.replace("/Output/multibench/", "/Output/probe/multibench/")
    parent = os.path.dirname(root)
    if not os.path.isdir(parent):
        return None
    for d in os.listdir(parent):
        if d.startswith(name.split("_seed")[0]) and "seed" in d:
            p = os.path.join(parent, d, "probe_cka.json")
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        return json.load(f).get("cka_overall")
                except Exception:
                    return None
    return None


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--enc_dir", help="a single training output dir (contains proj_v.pth)")
    g.add_argument("--scan", help="directory to scan recursively for runs")
    ap.add_argument("--alpha", type=float, default=None, help="override alpha (older ckpts lack it)")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--save_json", default=None,
                    help="Write results here. Put it under $SCRATCH/Output/ so the "
                         "neurospin mirror picks it up (only *.pth is excluded).")
    args = ap.parse_args()

    if args.enc_dir:
        a = analyse(args.enc_dir, args.alpha, args.rank)
        if args.save_json and a:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
            with open(args.save_json, "w") as f:
                json.dump({"runs": [{"run": os.path.basename(args.enc_dir), **a}]}, f, indent=2)
            print(f"\n  saved -> {args.save_json}")
        return

    runs = []
    for root, _d, files in os.walk(args.scan):
        if "proj_v.pth" in files or ("proj_v_r.pth" in files and "proj_v_u.pth" in files):
            runs.append(root)
    if not runs:
        print(f"No runs with proj_v.pth found under {args.scan}")
        return

    print(f"Found {len(runs)} run(s) under {args.scan}")
    summary = []
    for rdir in sorted(runs):
        a = analyse(rdir, args.alpha, args.rank, quiet=True)
        if a:
            summary.append((os.path.basename(rdir), a, _cka_of(rdir)))

    print(f"\n{'='*104}")
    print(f"  SUMMARY — adapter magnitude (rho_R/rho_U) and branch alignment (rho_cross) vs CKA")
    print(f"{'='*104}")
    print(f"  {'run':58s} {'a/r':>5s} {'rho_R':>7s} {'rho_U':>7s} {'rho_x':>7s} {'CKA':>6s}")
    for n, a, c in summary:
        g = lambda k: (f"{a[k]:7.4f}" if k in a else "      —")
        print(f"  {n[:58]:58s} {a.get('scale',1):5.2g} {g('rho_R')} {g('rho_U')} "
              f"{a['rho_cross']:7.4f} {(f'{c:.3f}' if c is not None else '—'):>6s}")

    pts = [(a["rho_cross"], c) for _n, a, c in summary if c is not None]
    if len(pts) >= 3:
        import statistics as st
        x = [p[0] for p in pts]; y = [p[1] for p in pts]
        mx, my = st.mean(x), st.mean(y)
        num = sum((u - mx) * (v - my) for u, v in zip(x, y))
        den = (sum((u - mx) ** 2 for u in x) * sum((v - my) ** 2 for v in y)) ** 0.5
        if den:
            print(f"\n  corr(rho_cross, CKA) = {num/den:+.3f}   over n={len(pts)} runs")
    pts2 = [(a["rho_R"], c) for _n, a, c in summary if c is not None]
    if len(pts2) >= 3:
        import statistics as st
        x = [p[0] for p in pts2]; y = [p[1] for p in pts2]
        mx, my = st.mean(x), st.mean(y)
        num = sum((u - mx) * (v - my) for u, v in zip(x, y))
        den = (sum((u - mx) ** 2 for u in x) * sum((v - my) ** 2 for v in y)) ** 0.5
        if den:
            print(f"  corr(rho_R,     CKA) = {num/den:+.3f}")

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        payload = {"scanned": args.scan,
                   "runs": [{"run": n, **a, "cka_overall": c} for n, a, c in summary]}
        with open(args.save_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\n  saved {len(summary)} run(s) -> {args.save_json}")


if __name__ == "__main__":
    main()
