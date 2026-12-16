"""Experiment 31A (inference only, frozen checkpoints): representation-quality audit of STEER V2.0 against strong
preference-independent models, at every representation level and label budget. No encoder is trained.

Models (3 seeds each, cwes for V2-code models; final weights for the V1-code baselines):
  STEER V2.0 (D)                 exp27_cond_d9600unifullexcl   read at each factor's OWN vertex, and at the centroid
  plain preference-independent   exp29_off_unifull_C  (= FactorCL objective + mined U1)
  plain specialists              exp29_off_unifull_{R,U1,U2}   read for their own factor
  SimCLR + mined                 exp29_off_simclrmined_U1U2
  SimCLR, CoMM, FactorCL         exp30 V1-code baselines (native objectives)
Representation levels per modality: conv1..conv5 (post-ReLU, adaptive-average-pooled to 2 x 2 -- identical pooling for
every model), the final linear layer before normalisation, the encoder output h, the projection heads (r / u, where the
model has them); fused: [h1; h2] (CoMM: its joint CLS token). Factors: R from M1 and M2, U1 from M1, U2 from M2, and all
three from the fused representation.
Probes (same splits / draws as every STEER V2 analysis): linear logistic regression (probe_encoders.probe) at k = 1, 5, 10
(10 draws), 25, 50, 100 (5 draws) and full labels; a nonlinear MLP probe (256 ReLU, weight decay on validation CE, early
stopping on validation) reporting held-out accuracy AND the information lower bound I_LB = H(Y) - CE (bits) at full labels.
Output: one JSON per checkpoint: rows {model, seed, read, stage, rep, factor, k, linear acc (held-out / test) | mlp acc, I_LB}.

    python3 steer_v2/exp31a_quality_audit/quality_audit.py --model D --seed 42 --out <dir>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp28_steer_v2_reference"),
                os.path.join(HERE, "..", "exp07_final_benchmark")]
import common as C                                                   # noqa: E402
from probe_encoders import Imgs, probe, N_TRAIN, N_TEST              # noqa: E402
from lib.paths import PHASES                                         # noqa: E402

RELU_IDX = {1: "conv1", 4: "conv2", 7: "conv3", 9: "conv4", 11: "conv5"}
N_CLS = {"R": 15, "U1": 10, "U2": 10}
KS = {1: 10, 5: 10, 10: 10, 25: 5, 50: 5, 100: 5}
V2 = {"D": "exp27_cond_d9600unifullexcl", "P_C": "exp29_off_unifull_C", "P_R": "exp29_off_unifull_R", "P_U1": "exp29_off_unifull_U1",
      "P_U2": "exp29_off_unifull_U2", "SimCLR+mined": "exp29_off_simclrmined_U1U2"}
V1 = {"SimCLR": "simclr_both", "CoMM": "comm", "FactorCL": "factorcl_heads"}
OWN = {"P_R": ("R",), "P_U1": ("U1",), "P_U2": ("U2",)}               # specialists: only their own factor


@torch.no_grad()
def alexnet_stages(features, x):
    """conv1..conv5 post-ReLU (2 x 2 pooled) and the last feature map, for any torchvision-AlexNet `features`."""
    out = {}
    for j, mod in enumerate(features):
        x = mod(x)
        if j in RELU_IDX:
            out[RELU_IDX[j]] = F.adaptive_avg_pool2d(x, 2).flatten(1)
    return out, x


@torch.no_grad()
def extract(model_key, M, X, read, device, bs=250):
    """{split: {rep_name: array}} at preference `read` (V2 models) -- every stage of both modalities + heads + fused."""
    R = {}
    for s, (x1, x2) in X.items():
        acc = {}
        for i in range(0, len(x1), bs):
            a, b = x1[i:i + bs].to(device), x2[i:i + bs].to(device)
            d = {}
            if model_key in V2:
                import simplex_diagnostics as S
                (wr1, wu1), (wr2, wu2) = C.mix(read)
                o1 = S.forward(M["enc_m1"], a, wr1, wu1, layers=True); o2 = S.forward(M["enc_m2"], b, wr2, wu2, layers=True)
                for k_ in RELU_IDX.values():
                    d[f"m1_{k_}"], d[f"m2_{k_}"] = o1[k_], o2[k_]
                d.update(m1_pre=o1["prenorm"], m2_pre=o2["prenorm"], m1_h=o1["h"], m2_h=o2["h"],
                         m1_head_r=M["proj_r1"](o1["h"]), m1_head_u=M["proj_u1"](o1["h"]), m2_head_r=M["proj_r2"](o2["h"]), m2_head_u=M["proj_u2"](o2["h"]),
                         fused=torch.cat([o1["h"], o2["h"]], 1))
            elif model_key == "CoMM":
                for m_, xx, enc in (("m1", a, M["fus"].encoders[0]), ("m2", b, M["fus"].encoders[1])):
                    st, _ = alexnet_stages(enc.features, xx)
                    d.update({f"{m_}_{k_}": v for k_, v in st.items()})
                z = M["fus"]([a, b], mask_modalities=[[True, False], [False, True], [True, True]])
                d.update(m1_h=z[0], m2_h=z[1], fused=z[2])
            else:
                for m_, xx, enc in (("m1", a, M["e1"]), ("m2", b, M["e2"])):
                    st, fm = alexnet_stages(enc.features, xx)
                    d.update({f"{m_}_{k_}": v for k_, v in st.items()})
                    pre = enc.classifier(torch.flatten(enc.avgpool(fm), 1))
                    d[f"{m_}_pre"], d[f"{m_}_h"] = pre, F.normalize(pre, dim=-1)
                d["fused"] = torch.cat([d["m1_h"], d["m2_h"]], 1)
                if model_key == "FactorCL":
                    d.update(m1_head_r=M["r"](d["m1_h"]), m1_head_u=M["u"](d["m1_h"]), m2_head_u=M["u2"](d["m2_h"]))
            for k_, v in d.items():
                acc.setdefault(k_, []).append(v.float().cpu())
        R[s] = {k_: torch.cat(v).numpy() for k_, v in acc.items()}
    return R


def mlp_probe(Xtr, ytr, Xva, yva, Xev, yev, Xte, yte, n_cls, device):
    """nonlinear probe: held-out / test accuracy and I_LB (bits); weight decay on validation CE, early stopping."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    t = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)   # noqa: E731
    ztr, zva, zev, zte = t(Xtr), t(Xva), t(Xev), t(Xte)
    ttr, tva = torch.tensor(ytr, device=device), torch.tensor(yva, device=device)
    best = None
    for wd in (1e-4, 1e-3, 1e-2, 1e-1):
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(ztr.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, n_cls)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        bv, bst = float("inf"), None
        for ep in range(400):
            opt.zero_grad(); F.cross_entropy(net(ztr), ttr).backward(); opt.step()
            if ep % 5 == 4:
                with torch.no_grad():
                    v = float(F.cross_entropy(net(zva), tva))
                if v < bv:
                    bv, bst = v, {k: x.clone() for k, x in net.state_dict().items()}
        if best is None or bv < best[0]:
            best = (bv, net, bst)
    net = best[1]; net.load_state_dict(best[2])
    with torch.no_grad():
        le = net(zev); lt = net(zte)
        ce = float(F.cross_entropy(le, torch.tensor(yev, device=device))) / math.log(2)
        p = np.bincount(yev) / len(yev); p = p[p > 0]
        return dict(mlp_heldout=float((le.argmax(1).cpu().numpy() == yev).mean()), mlp_test=float((lt.argmax(1).cpu().numpy() == yte).mean()),
                    I_LB=float(-(p * np.log2(p)).sum()) - ce)


def load(model_key, seed, device, root=None):
    if model_key in V2:
        m, cfg = C.load(str((root or PHASES["exp29"].parent / "checkpoints")) + f"/{V2[model_key]}_s{seed}", "cwes", device)
        for v in m.values():
            v.eval()
        return m, cfg
    sys.path.insert(0, os.path.join(HERE, "..", "exp30_synthetic_comparison"))
    import eval_fixed_methods as E
    return E.load_method(V1[model_key], seed, device), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(V2) + list(V1), required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--n-jobs", type=int, default=14)
    ap.add_argument("--n-train", type=int, default=None, help="smoke test only")
    ap.add_argument("--ckpt-root", default=None, help="smoke test only: alternative checkpoint root")
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.model}_s{a.seed}.json")
    recs = json.load(open(os.path.join(C.DATA, "metadata.json"))); held = json.load(open(os.path.join(C.DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if a.n_train:
        split = {s: v[:a.n_train] for s, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in N_CLS} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(DataLoader(Imgs(C.DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    M, cfg = load(a.model, a.seed, a.device, a.ckpt_root)
    if a.model == "D":
        reads = {"own_R": (C.PREFS["R"], ("R",)), "own_U1": (C.PREFS["U1"], ("U1",)), "own_U2": (C.PREFS["U2"], ("U2",)), "centroid": (C.PREFS["C"], ("R", "U1", "U2"))}
    elif a.model in V2:
        reads = {"fixed": (tuple(cfg["train_lam"]), OWN.get(a.model, ("R", "U1", "U2")))}
    else:
        reads = {"fixed": (C.PREFS["C"], ("R", "U1", "U2"))}
    rows = []
    for rname, (lam, facs) in reads.items():
        Fe = extract(a.model, M, X, lam, a.device)
        tasks = []
        for rep in Fe["train"]:
            mod = rep.split("_")[0]
            for f in facs:
                if (mod == "m1" and f in ("R", "U1")) or (mod == "m2" and f in ("R", "U2")) or (rep == "fused"):
                    tasks.append((rep, f))
        jobs, meta = [], []
        for rep, f in tasks:
            tests = {s: (Fe[s][rep], lab[s][f]) for s in ("test", "heldout")}
            args = (Fe["train"][rep], lab["train"][f], Fe["val"][rep], lab["val"][f], tests)
            for k, nd in list(KS.items()) + [(0, 1)]:
                for d in (range(42, 42 + nd) if k else [None]):
                    jobs.append(delayed(probe)(*args, k=k, draw=d, n_cls=N_CLS[f])); meta.append(dict(rep=rep, factor=f, k=k, draw=d))
        out = Parallel(n_jobs=a.n_jobs, prefer="threads")(jobs)
        for mm, o in zip(meta, out):
            rows.append(dict(model=a.model, seed=a.seed, read=rname, lam=list(lam), kind="linear", **mm, heldout=o["heldout"], test=o["test"]))
        for rep, f in tasks:
            r = mlp_probe(Fe["train"][rep], lab["train"][f], Fe["val"][rep], lab["val"][f], Fe["heldout"][rep], lab["heldout"][f],
                          Fe["test"][rep], lab["test"][f], N_CLS[f], a.device)
            rows.append(dict(model=a.model, seed=a.seed, read=rname, lam=list(lam), kind="mlp", rep=rep, factor=f, k=0, draw=None,
                             dim=int(Fe["train"][rep].shape[1]), **r))
        print(f"{a.model} s{a.seed} {rname}: {len(tasks)} tasks, {time.time() - t0:.0f}s", flush=True)
        json.dump(dict(model=a.model, seed=a.seed, rows=rows, minutes=(time.time() - t0) / 60), open(fp, "w"))
    print("->", fp)


if __name__ == "__main__":
    main()
