"""Exp27 (inference only): gradient specialisation of the adapters in trained models.

For each checkpoint (cwes) and preference set (the R, U1, U2 vertices, the centroid, and the last-step PaLoRA training set),
on 4 fixed training batches of 32 (9,600-pair data; the mined partner view for mining models), we compute the UNRESTRICTED
gradient of each lambda-weighted objective (L_R, L_U1, L_U2) w.r.t. each adapter group (M1 R, M1 U, M2 R, M2 U) and report
  own share  = ||g_own|| / sum_o ||g_o||  (own = L_R for R adapters, L_U1 for M1 U adapters, L_U2 for M2 U adapters)
  cos        between the own objective's gradient and the sum of the others on that group
i.e. how much of each adapter's (unrestricted) learning signal comes from its own objective at the trained parameters.

    python3 steer_v2/exp27_exclusive_routing/audit_specialisation.py --ckpts <dir> --runs <names> --out <dir>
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
import common as C                                  # noqa: E402
from lib.paths import PHASES                        # noqa: E402

GRP = {"M1 R adapters": ("enc_m1", ("A_r", "B_r"), 0), "M1 U adapters": ("enc_m1", ("A_u", "B_u"), 1),
       "M2 R adapters": ("enc_m2", ("A_r", "B_r"), 0), "M2 U adapters": ("enc_m2", ("A_u", "B_u"), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--which", default="cwes"); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, "specialisation.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    xd = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
    total = 200 * 18
    psets = {"R vertex": [C.PREFS["R"]], "U1 vertex": [C.PREFS["U1"]], "U2 vertex": [C.PREFS["U2"]], "centroid": [C.PREFS["C"]],
             "training set (last step)": C.schedule_prefs("palora", T.GRID, total - 1, total)}
    for run in a.runs:
        if run in res or not os.path.exists(os.path.join(a.ckpts, run, "config.json")):
            continue
        m, cfg = C.load(os.path.join(a.ckpts, run), a.which, a.device)
        for v in m.values():
            v.train()
        mined = cfg.get("u1_loss") == "mined"
        if mined:
            mp = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{cfg['seed']}.npz"))["full"]
            ds = T.MinedExpanded(C.DATA, xd, mp); T.U1_MODE, T.NN_ALPHA = "mined_full", float(cfg.get("nn_weight", 1.0))
        else:
            ds = T.ExpandedTrain(C.DATA, xd); T.U1_MODE = "ntxent"
        groups = {k: [p for n, p in m[e].named_parameters() if any(s in n for s in keys)] for k, (e, keys, _) in GRP.items()}
        out = {}
        for pname, prefs in psets.items():
            acc = {k: [None, None, None] for k in GRP}
            dl = DataLoader(ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=8)
            for bi, batch in enumerate(dl):
                if bi == 4:
                    break
                views = batch[0] if mined else batch
                for lam in prefs:
                    torch.manual_seed(100 + bi)
                    if mined:
                        T.U1_SHAPE_SIM = torch.zeros(1, device=a.device); T.MINED_P = (batch[2].to(a.device), (batch[3] >= 0).to(a.device))
                    T.CAPTURE_TERMS = True
                    T.objective(m, views, [lam], False, a.device)
                    T.CAPTURE_TERMS = False
                    terms, T.OBJ_TERMS = T.OBJ_TERMS, None
                    for k in GRP:
                        for o, t in enumerate(terms):
                            g = torch.autograd.grad(t / len(prefs), groups[k], allow_unused=True, retain_graph=True)
                            f = torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p, x in zip(groups[k], g)]).double().cpu()
                            acc[k][o] = f if acc[k][o] is None else acc[k][o] + f
                    T.U1_SHAPE_SIM = None; T.MINED_P = None
                    del terms
            rows = {}
            for k, (_, _, own) in GRP.items():
                gs = acc[k]; nrm = [float(x.norm()) for x in gs]
                others = sum(gs[o] for o in range(3) if o != own)
                rows[k] = dict(norms=nrm, own_share=nrm[own] / max(sum(nrm), 1e-30),
                               cos_own_vs_others=float(gs[own] @ others / (gs[own].norm() * others.norm() + 1e-30)) if others.norm() > 0 else None)
            out[pname] = rows
        res[run] = out
        json.dump(res, open(fp, "w"), indent=1)
        print(run, {p: {k: round(v["own_share"], 2) for k, v in r.items()} for p, r in out.items()}, flush=True)
    fams = {}
    for run in res:
        fams.setdefault(run.rsplit("_s", 1)[0], []).append(run)
    L = ["# EXP27 — gradient specialisation of the adapters (unrestricted gradients at trained parameters; own-objective share of each adapter group's gradient)", "",
         "Own = L_R for R adapters, L_U1 for M1 U adapters, L_U2 for M2 U adapters. Mean over seeds; 4 batches of 32.", ""]
    for pname in psets:
        L += [f"## {pname}", "", "| model | M1 R adapters | M1 U adapters | M2 R adapters | M2 U adapters |", "|---|---|---|---|---|"]
        for f, runs in fams.items():
            L.append(f"| {f} | " + " | ".join(f"{np.mean([res[r][pname][k]['own_share'] for r in runs]):.2f}" for k in GRP) + " |")
        L.append("")
    open(os.path.join(a.out, "EXP27_adapter_gradient_specialisation.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
