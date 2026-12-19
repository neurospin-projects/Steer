"""Experiment 37, Part II section 16: calibrate the covariance weight gamma on FROZEN checkpoints (never on test results).

Reference checkpoints = the CLUB-free conditional reference B of each dataset (MultiBench: Exp35 V2_exclusive_lc0;
Trifeature: Exp29 cond_unifullexcl_club0), 3 seeds, cwes / final. On 4 training batches, at the centroid, the U_k-heavy
point and the U_k vertex, for each modality k and each parameter group L_Uk may update under exclusive routing
(U-adapter and base weight of every LoRA layer, other base parameters, the u_k head):
    g_con = grad of the unweighted unique contrastive objective,   g_cov = grad of L_cov_k (asymmetric, r_k detached)
    rho = ||g_cov|| / ||g_con||  (per group),  cos(g_cov, g_con)
PRESPECIFIED rule: rho* = median of rho over modalities x points x groups x seeds; gamma_level = target / rho* for the
targets weak 0.1, moderate 0.5, strong 1.0 (the penalty's gradient is that fraction of the contrastive gradient).
MultiBench also reports rho at random initialisation (secondary; not used for gamma).
    python3 steer_v2/exp37_unique_objectives/calib37.py --dataset avmnist --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp36_critic_annealing")]
import critic36 as C36                                         # noqa: E402  (frozen-model providers Real / Trif)
import objectives37 as O37                                     # noqa: E402

REF = {"mosei_multitask": "V2_exclusive_lc0", "avmnist": "V2_exclusive_lc0", "trifeature": "exp29_cond_unifullexcl_club0_s{seed}"}
TARGETS = {"weak": 0.1, "moderate": 0.5, "strong": 1.0}
POINTS = {"v": {"C": (1 / 3, 1 / 3, 1 / 3), "U1-heavy": (0.25, 0.5, 0.25), "U1": (0.0, 1.0, 0.0)},
          "t": {"C": (1 / 3, 1 / 3, 1 / 3), "U2-heavy": (0.25, 0.25, 0.5), "U2": (0.0, 0.0, 1.0)}}


def flat(gs, ps):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gs)]).double()


def measure(P, n_batches):
    rows = []
    batches = [P.batch() for _ in range(n_batches)]
    states = [getattr(P, "mined", None)] if hasattr(P, "mined") else None
    for mod in ("v", "t"):
        k = 1 if mod == "v" else 2
        for pn, lam in POINTS[mod].items():
            acc = {}
            for bi, b in enumerate(batches):
                if states is not None and bi != len(batches) - 1:
                    continue                                    # Trifeature: the mined-positive state belongs to the last batch
                u, r = P.ur(b, lam, mod)
                con = P.ssl(b, lam, mod) / lam[k]               # unweighted unique contrastive objective
                cov = O37.cov_loss(r, u, "asym")
                for g, ps in P.G.items():
                    if not P.allowed[(mod, g)]:
                        continue
                    for name, term in (("con", con), ("cov", cov)):
                        f = flat(torch.autograd.grad(term, ps, retain_graph=True, allow_unused=True), ps)
                        acc[(name, g)] = f if (name, g) not in acc else acc[(name, g)] + f
            for g in P.G:
                if not P.allowed[(mod, g)] or ("con", g) not in acc:
                    continue
                nc, nv = float(acc[("con", g)].norm()), float(acc[("cov", g)].norm())
                if nc > 1e-12:
                    rows.append(dict(mod=mod, point=pn, group=g, con=nc, cov=nv, rho=nv / nc,
                                     cos=float(acc[("con", g)] @ acc[("cov", g)] / (nc * nv)) if nv > 1e-20 else None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(REF)); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--n-batches", type=int, default=4); ap.add_argument("--seeds", default="42,43,44")
    a = ap.parse_args()
    res = dict(dataset=a.dataset, reference=REF[a.dataset], targets=TARGETS, seeds={}, init={})
    allrho = []
    for s in [int(x) for x in a.seeds.split(",")]:
        ns = argparse.Namespace(device=a.device, seed=s, dataset=a.dataset, model=REF[a.dataset], run=REF[a.dataset].format(seed=s))
        P = C36.Trif(ns) if a.dataset == "trifeature" else C36.Real(ns)
        rows = measure(P, a.n_batches)
        res["seeds"][s] = rows; allrho += [r["rho"] for r in rows]
        print(f"  seed {s}: median rho {np.median([r['rho'] for r in rows]):.4g} over {len(rows)} group x point x modality cells", flush=True)
        if a.dataset != "trifeature" and s == 42:               # secondary: a freshly initialised model of the same architecture
            import train_mb_v2 as TR
            from gradients34 import param_groups
            torch.manual_seed(s)
            P.ev, P.et, P.heads, _, _ = TR.build(a.dataset, a.device)
            for x in (P.ev, P.et, *P.heads.values()):
                x.eval()
            P.G = param_groups(P.ev, P.et, P.heads); RG = TR.groups(P.ev, P.et, P.heads)
            P.allowed = {(m, g): all(any(p is q for q in RG["U1" if m == "v" else "U2"]) for p in ps) for m in ("v", "t") for g, ps in P.G.items()}
            ri = measure(P, a.n_batches)
            res["init"] = dict(rows=ri, median_rho=float(np.median([r["rho"] for r in ri])))
    rho = float(np.median(allrho))
    res["median_rho"] = rho
    res["gamma"] = {lv: t / rho for lv, t in TARGETS.items()}
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"calib_{a.dataset}.json")
    json.dump(res, open(fp, "w"), indent=1)
    print(f"{a.dataset}: median rho {rho:.4g} -> gamma {res['gamma']} -> {fp}", flush=True)


if __name__ == "__main__":
    main()
