"""Exp25 part 1 (inference only): where does the ADDITIONAL mined-positive term push the parameters, compared with the
original U1 objective? Plus shape / deformation geometry of the encoder.

For each checkpoint (default: Exp24 M = exp24_cond_d9600full_s*, cwes), on fixed training batches (MinedExpanded over the
9,600 pairs, batch 64, fixed seeds) and at three preference sets -- the U1 vertex, the centroid, and the PaLoRA training
set at the LAST step (what the final updates used) -- we take the gradients of
    g_mined  = d MINED_TERM / d theta      (lambda_U1-weighted mined-positive share of the objective)
    g_u1     = d U1ORIG_TERM / d theta     (lambda_U1-weighted ORIGINAL L_U1 = NT-Xent + CLUB)
    g_total  = d objective / d theta       (everything: L_R, L_U1 incl. the mined term, L_U2)
per parameter group of the M1 path (train.route_groups: shared conv backbone, shared final linear, R adapters, U1 adapters,
heads r1 / u1) and report: norms, cos(g_mined, g_u1), cos(g_mined, g_total), the mined term's share of the total update
direction <g_mined, g_total> / ||g_total||^2, and the learning-rate-weighted norm lr_group * ||g_mined|| (adapters x10)
as an SGD-step proxy. (Adam's moment estimates are not stored in the checkpoints, so exact AdamW update contributions
cannot be reconstructed; the proxy is labelled as such.) Batch gradients are averaged over 8 batches.
Geometry (held-out 3,000, evaluation transform, encoder h): R margin (mean cos same-R minus different-R) and the
between-class variance share of R at the R vertex; the same for U1 at the U1 vertex.

    python3 steer_v2/exp25_gradient_routing/audit_gradients.py --ckpts <dir> --runs exp24_cond_d9600full_s42 ... --which cwes --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
import train as T                                              # noqa: E402
from common import DATA, PREFS, load, trunk, head, mix, schedule_prefs, LORA_LR_MULT   # noqa: E402
from probe_encoders import Imgs                                # noqa: E402
from lib.paths import PHASES                                   # noqa: E402

XD = PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"
GROUPS = ["backbone", "final_linear", "R_adapters", "U1_adapters", "head_r1", "head_u1"]


def flat(gs):
    return torch.cat([g.reshape(-1) for g in gs])


@torch.no_grad()
def geometry(m, recs, device):
    out = {}
    for fac, lam in (("R", PREFS["R"]), ("U1", PREFS["U1"])):
        (a, b), _ = mix(lam)
        X = np.concatenate([head(m["enc_m1"], trunk(m["enc_m1"], x.to(device)), a, b).cpu().numpy()
                            for x in DataLoader(Imgs(DATA, recs, "M1_path"), batch_size=250, num_workers=8)])
        y = np.array([r[fac] for r in recs])
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        i = np.random.default_rng(0).choice(len(X), 1500, replace=False)
        S = X[i] @ X[i].T; iu = np.triu_indices(1500, 1); same = (y[i][:, None] == y[i][None])[iu]
        mu = np.stack([X[y == c].mean(0) for c in np.unique(y)]); g = X.mean(0)
        sb = sum((y == c).sum() * ((mu[j] - g) ** 2).sum() for j, c in enumerate(np.unique(y)))
        out[fac] = dict(margin=float(S[iu][same].mean() - S[iu][~same].mean()), between_share=float(sb / ((X - g) ** 2).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--which", default="cwes")
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, "gradient_audit.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    total_steps = 200 * (2400 // 128)
    psets = {"U1 vertex": [PREFS["U1"]], "centroid": [PREFS["C"]],
             "training set, last step": schedule_prefs("palora", T.GRID, total_steps - 1, total_steps)}
    for run in a.runs:
        key = f"{run}|{a.which}"
        if key in res:
            continue
        ck = os.path.join(a.ckpts, run)
        if not os.path.exists(os.path.join(ck, "config.json")):
            continue
        m, cfg = load(ck, a.which, a.device)
        seed = cfg["seed"]
        mp = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{seed}.npz"))["full"]
        ds = T.MinedExpanded(DATA, str(XD), mp)
        G = T.route_groups(m)
        for v in m.values():
            v.train()                                      # training-mode forward (dropout etc. as in training)
        T.U1_MODE, T.NN_ALPHA = "mined_full", float(cfg.get("nn_weight", 1.0))
        T.CAPTURE_U1ORIG = True
        r_ = {"geometry": None, "prefs": {}}
        for pname, prefs in psets.items():
            acc = {k: {g: None for g in GROUPS} for k in ("mined", "u1", "total")}
            gen = torch.Generator().manual_seed(0)
            dl = DataLoader(ds, batch_size=64, shuffle=True, generator=gen, num_workers=8)
            for bi, (views, bidx, xp, pidx) in enumerate(dl):
                if bi == a.n_batches:
                    break
                torch.manual_seed(100 + bi)
                T.U1_SHAPE_SIM = torch.zeros(1, device=a.device)
                T.MINED_P = (xp.to(a.device), (pidx >= 0).to(a.device))
                loss, _ = T.objective(m, views, prefs, False, a.device)
                terms = {"mined": T.MINED_TERM, "u1": T.U1ORIG_TERM, "total": loss}
                for k, t in terms.items():
                    for gname in GROUPS:
                        ps = G[gname]
                        gr = torch.autograd.grad(t, ps, allow_unused=True, retain_graph=True)
                        f = flat([torch.zeros_like(p) if g is None else g for p, g in zip(ps, gr)]).double().cpu()
                        acc[k][gname] = f if acc[k][gname] is None else acc[k][gname] + f
                T.U1_SHAPE_SIM = None; T.MINED_P = None
            rows = {}
            for gname in GROUPS:
                gm, gu, gt = (acc[k][gname] / a.n_batches for k in ("mined", "u1", "total"))
                lr = a.lr * (LORA_LR_MULT if "adapters" in gname else 1.0)
                cs = lambda x, y: float(x @ y / (x.norm() * y.norm() + 1e-30))   # noqa: E731
                rows[gname] = dict(n_params=int(gm.numel()), norm_mined=float(gm.norm()), norm_u1=float(gu.norm()), norm_total=float(gt.norm()),
                                   cos_mined_u1=cs(gm, gu), cos_mined_total=cs(gm, gt),
                                   mined_share_of_update=float(gm @ gt / (gt @ gt + 1e-30)), lr_weighted_mined=lr * float(gm.norm()))
            tot_lr = sum(v["lr_weighted_mined"] for v in rows.values())
            for v in rows.values():
                v["share_of_lr_weighted_mined"] = v["lr_weighted_mined"] / max(tot_lr, 1e-30)
            r_["prefs"][pname] = rows
            print(run, pname, {g: (round(v["norm_mined"], 4), round(v["share_of_lr_weighted_mined"], 3)) for g, v in rows.items()}, flush=True)
        for v in m.values():
            v.eval()
        r_["geometry"] = geometry(m, held, a.device)
        res[key] = r_
        json.dump(res, open(fp, "w"), indent=1)
    L = ["# EXP25 part 1 — gradient audit of the mined-positive term (and encoder geometry)", "",
         "Mean over checkpoints listed; gradients averaged over 8 fixed training batches of 64. lr-weighted = learning rate x gradient norm "
         "(adapters 10x): an SGD-step proxy, not the AdamW update (moment estimates are not stored).", ""]
    for pname in psets:
        L += [f"## {pname}", "", "| group | params | ‖g_mined‖ | ‖g_U1 original‖ | ‖g_total‖ | cos(mined, U1 orig) | cos(mined, total) | mined share of update | share of lr-weighted mined step |",
              "|---|---|---|---|---|---|---|---|---|"]
        for gname in GROUPS:
            vs = [res[k]["prefs"][pname][gname] for k in res if pname in res[k]["prefs"]]
            if vs:
                mm = lambda f: np.mean([v[f] for v in vs])    # noqa: E731
                L.append(f"| {gname} | {vs[0]['n_params']:,} | {mm('norm_mined'):.2e} | {mm('norm_u1'):.2e} | {mm('norm_total'):.2e} | {mm('cos_mined_u1'):+.2f} | "
                         f"{mm('cos_mined_total'):+.2f} | {mm('mined_share_of_update'):+.2f} | {mm('share_of_lr_weighted_mined'):.2f} |")
        L.append("")
    L += ["## Encoder geometry (held-out, h)", "", "| checkpoint | R margin @R | R between-class share @R | U1 margin @U1 | U1 between-class share @U1 |", "|---|---|---|---|---|"]
    for k, v in res.items():
        g = v["geometry"]
        L.append(f"| {k} | {g['R']['margin']:.3f} | {g['R']['between_share']:.3f} | {g['U1']['margin']:.3f} | {g['U1']['between_share']:.3f} |")
    open(os.path.join(a.out, "EXP25_gradient_audit_and_geometry.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
