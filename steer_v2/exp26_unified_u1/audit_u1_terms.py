"""Exp26 (inference only): conflict between the instance-associated and mined-associated parts of each U1 objective.

For fixed-preference checkpoints of the current two-term form (A = Exp22 `full`: NT-Xent + A * mined term) and of the
Exp26 single-objective forms (mineonly / unified / unifiedconf), on 8 fixed training batches of 64 (MinedViews, the
seed-matched full-set partners, training augmentation), at the model's own preference, we take
    g_inst  = d(instance-associated term)  -- A: NT-Xent; unified: -log p(instance view) in the shared softmax
    g_mined = d(mined-associated term)     -- A: A * separate mined InfoNCE; unified: -A log p(partner) (shared softmax)
per parameter group of the M1 path (shared conv, shared final linear, R / U1 adapters, heads r1 / u1) and report norms and
cos(g_inst, g_mined) (negative = the two parts push the parameters in opposing directions). A = 1 (post-warm-up value).
Label diagnostics (scoring only): partner precision, share of anchors whose partner image is in the batch.

    python3 steer_v2/exp26_unified_u1/audit_u1_terms.py --ckpts <dir> --runs exp22_fixed_full_U1_s42 exp26_fixed_unified_U1_s42 ... --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
import train as T                                   # noqa: E402
from common import DATA, PREFS, load                # noqa: E402

GROUPS = ["backbone", "final_linear", "R_adapters", "U1_adapters", "head_u1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--which", default="best"); ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, "u1_term_audit.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    recs = json.load(open(os.path.join(DATA, "metadata.json")))[:2400]
    U = torch.tensor([r["U1"] for r in recs])
    for run in a.runs:
        if run in res or not os.path.exists(os.path.join(a.ckpts, run, "config.json")):
            continue
        m, cfg = load(os.path.join(a.ckpts, run), a.which, a.device)
        seed, lam = cfg["seed"], tuple(cfg["train_lam"])
        mz = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining_s{seed}.npz"))
        part = mz["full"]
        dsc = mz["desc"]; sim_p = (dsc * dsc[np.maximum(part, 0)]).sum(1)
        conf = torch.tensor(sim_p.argsort().argsort() / (len(sim_p) - 1), dtype=torch.float32)
        ds = T.MinedViews(DATA, part)
        G = T.route_groups(m)
        for v in m.values():
            v.train()
        T.U1_MODE, T.NN_ALPHA, T.CAPTURE_U1ORIG = "mined_full", 1.0, True
        T.U1_FORM = cfg.get("u1_form")
        acc = {k: {g: None for g in GROUPS} for k in ("inst", "mined")}
        diag = []
        dl = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=8)
        for bi, (views, bidx, xp, pidx) in enumerate(dl):
            if bi == a.n_batches:
                break
            torch.manual_seed(100 + bi)
            T.U1_SHAPE_SIM = torch.zeros(1, device=a.device)
            T.MINED_P = (xp.to(a.device), (pidx >= 0).to(a.device))
            T.MINED_IDX = (bidx, pidx, conf[bidx])
            T.objective(m, views, [lam], False, a.device)
            ti, tm = T.U1_PARTS
            for k, t in (("inst", ti), ("mined", tm)):
                for g in GROUPS:
                    if not t.requires_grad:                       # e.g. mineonly has no instance term: zero gradient
                        gr = [None] * len(G[g])
                    else:
                        gr = torch.autograd.grad(t, G[g], allow_unused=True, retain_graph=True)
                    f = torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p, x in zip(G[g], gr)]).double().cpu()
                    acc[k][g] = f if acc[k][g] is None else acc[k][g] + f
            diag.append([float((U[pidx] == U[bidx]).float().mean()), float(np.isin(pidx.numpy(), bidx.numpy()).mean())])
            T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None; T.U1_PARTS = None
        rows = {}
        for g in GROUPS:
            gi, gm = acc["inst"][g] / a.n_batches, acc["mined"][g] / a.n_batches
            rows[g] = dict(norm_inst=float(gi.norm()), norm_mined=float(gm.norm()),
                           cos=float(gi @ gm / (gi.norm() * gm.norm() + 1e-30)) if gi.norm() > 0 and gm.norm() > 0 else None)
        d = np.mean(diag, 0)
        res[run] = dict(form=T.U1_FORM or "two-term (current)", groups=rows, partner_precision=float(d[0]), partner_in_batch=float(d[1]))
        print(run, res[run]["form"], {g: (round(v["norm_inst"], 3), round(v["norm_mined"], 3), None if v["cos"] is None else round(v["cos"], 2)) for g, v in rows.items()}, flush=True)
        json.dump(res, open(fp, "w"), indent=1)
    L = ["# EXP26 — gradient conflict between the instance- and mined-associated parts of the U1 objective", "",
         "Fixed-preference checkpoints, own preference, 8 training batches of 64; A = 1. Cells: ‖g_inst‖ / ‖g_mined‖ / cos(g_inst, g_mined). "
         "Mean over the checkpoints of each form and arm.", "", "| form | arm | n | " + " | ".join(GROUPS) + " | partner precision | partner in batch |",
         "|---|---|---|" + "---|" * (len(GROUPS) + 2)]
    keys = sorted({(v["form"], k.rsplit("_s", 1)[0].rsplit("_", 1)[1]) for k, v in res.items()})
    for form, arm in keys:
        ks = [k for k, v in res.items() if v["form"] == form and k.rsplit("_s", 1)[0].endswith("_" + arm)]
        cells = []
        for g in GROUPS:
            cs = [res[k]["groups"][g]["cos"] for k in ks if res[k]["groups"][g]["cos"] is not None]
            cells.append(f"{np.mean([res[k]['groups'][g]['norm_inst'] for k in ks]):.2e} / {np.mean([res[k]['groups'][g]['norm_mined'] for k in ks]):.2e} / "
                         + ("–" if not cs else f"{np.mean(cs):+.2f}"))
        L.append(f"| {form} | {arm} | {len(ks)} | " + " | ".join(cells) + f" | {np.mean([res[k]['partner_precision'] for k in ks]) * 100:.0f} % | "
                 f"{np.mean([res[k]['partner_in_batch'] for k in ks]) * 100:.1f} % |")
    open(os.path.join(a.out, "EXP26_u1_term_gradient_conflict.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
