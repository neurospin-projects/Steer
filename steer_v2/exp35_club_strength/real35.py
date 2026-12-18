"""Experiment 35, Phase C (sections 11, 15, 16) on MultiBench checkpoints: head-to-head dependence, cross-head
predictability (train -> validation -> test, shuffled-pair controls), HSIC, CLUB-critic reliability, collapse controls.

Points: conditional models R / U1 / U2 / centroid / the three mixed points; pinned models their training preference;
plain models their single representation. Rows: 6000 train, 2000 validation, 2000 test samples (fixed indices).
Pairs: r1-u1, r2-u2, r1-r2, r1-u2, r2-u1, u1-u2; cross-modal predictions u1 <- h2, u1 <- r2, u2 <- h1, u2 <- r1.
Critic reliability on (u1 | r1) and (u2 | r2) with STEER's critic class (fresh critics: the trained ones were not saved).

    python3 steer_v2/exp35_club_strength/real35.py --dataset mosei_multitask --model V2_exclusive --seed 42 --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp33_real_world_audit"), os.path.join(HERE, "..", "exp34_real_specialists")]
import common33 as C                                 # noqa: E402
import dep_core as D                                 # noqa: E402
from diagnostics34 import labels_for                 # noqa: E402
P = C.P
PAIRS = (("r1", "u1"), ("r2", "u2"), ("r1", "r2"), ("r1", "u2"), ("r2", "u1"), ("u1", "u2"))
CROSS = (("h2", "u1"), ("r2", "u1"), ("h1", "u2"), ("r1", "u2"))         # (input, target)
N = {"train": 6000, "valid": 2000, "test": 2000}


def heads(M, ds, sp, lam, device):
    hv, ht, y = C.extract(M, ds, sp, lam, device)
    B = C.blocks(M, hv, ht, device)
    comp = C.components(hv, ht, B)
    return {"h1": comp["raw_M1"], "h2": comp["raw_M2"], "r1": comp["r1"], "r2": comp["r2"], "u1": comp["u1"], "u2": comp["u2"],
            "R": comp["R_fused"], "fused": comp["fused_fixed"]}, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--critic-steps", type=int, default=1500)
    ap.add_argument("--points", default=None, help="comma list (R,U1,U2,C,R-heavy,U1-heavy,U2-heavy); default all for conditional")
    ap.add_argument("--small", action="store_true", help="SMOKE ONLY")
    a = ap.parse_args()
    reg = C.registry(a.dataset)
    if a.model not in reg:
        print(f"[missing] {a.model}"); return
    tmpl, _, fam, kind = reg[a.model]; d = tmpl.format(seed=a.seed)
    if not os.path.exists(os.path.join(d, "train_meta.json")):
        print(f"[missing checkpoint] {d}"); return
    if a.small:
        N.update(train=600, valid=300, test=300)
    t0 = time.time()
    M = C.load(d, a.dataset, a.device)
    allp = {"R": C.VERTICES["R"], "U1": C.VERTICES["U1"], "U2": C.VERTICES["U2"], "C": C.CENTROID, **C.MIXED}
    if kind == "conditioned" and M["cond"]:
        pts = {k: allp[k] for k in (a.points.split(",") if a.points else allp)}
    else:
        pts = {"pinned": C.pin(M) if kind in ("pinned", "pinned_centroid") else C.CENTROID}
    tasks = P.usable_tasks(a.dataset) if P.is_multitask_dataset(a.dataset) else ["-"]
    P._MT_TASK[0] = tasks[0] if P.is_multitask_dataset(a.dataset) else None
    res = dict(dataset=a.dataset, model=a.model, seed=a.seed, kind=kind, ckpt=d, lam_club=M["meta"].get("lam_club"), points={})
    for pn, lam in pts.items():
        F, Y = {}, {}
        for sp in ("train", "valid", "test"):
            f, y = heads(M, a.dataset, sp, lam, a.device)
            idx = np.sort(np.random.default_rng({"train": 0, "valid": 1, "test": 2}[sp]).choice(len(y), min(N[sp], len(y)), replace=False))
            F[sp] = {k: v[idx] for k, v in f.items()}
            Y[sp] = {t: labels_for(a.dataset, sp, len(y), t, y)[idx] for t in tasks} if a.dataset == "mosei_multitask" else {"-": y[idx]}
        out = {"pairs": {}, "cross": {}, "collapse": {}, "critic": {}}
        for x, z in PAIRS:
            e = dict(lin_cka=D.lin_cka(F["test"][x], F["test"][z]), rbf_cka=D.rbf_cka(F["test"][x], F["test"][z]),
                     hsic=D.hsic_test(F["test"][x], F["test"][z]))
            e[f"{z}<-{x}"] = D.predictability(F["train"][x], F["train"][z], F["valid"][x], F["valid"][z], F["test"][x], F["test"][z])
            e[f"{x}<-{z}"] = D.predictability(F["train"][z], F["train"][x], F["valid"][z], F["valid"][x], F["test"][z], F["test"][x])
            out["pairs"][f"{x}~{z}"] = e
        for x, z in CROSS:
            out["cross"][f"{z}<-{x}"] = D.predictability(F["train"][x], F["train"][z], F["valid"][x], F["valid"][z], F["test"][x], F["test"][z])
        for k in ("h1", "h2", "r1", "r2", "u1", "u2", "R", "fused"):
            out["collapse"][k] = D.collapse(F["test"][k], Y["test"])
        for u, r in (("u1", "r1"), ("u2", "r2")):
            out["critic"][f"{u}|{r}"] = D.critic_reliability(F["train"][u], F["train"][r], F["valid"][u], F["valid"][r], a.device,
                                                             steps=200 if a.small else a.critic_steps)
        out["lam"] = list(lam); res["points"][pn] = out
        print(f"  {a.dataset} {a.model} s{a.seed} {pn} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.dataset}__{a.model}__s{a.seed}.json")
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w"))
    print("->", fp, flush=True)


if __name__ == "__main__":
    main()
