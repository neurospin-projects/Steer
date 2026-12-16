"""Experiment 32 Part A (inference only): layer-specific adapter-strength diagnostics on STEER V2.0 (Exp27 D, cwes).

Intervention: for an adapter family f in an encoder and a set of adapted layers L, every layer l in L gets
    W_eff(l) = W_base(l) + s * lam_R * dW_R(l) + s * alpha * lam_U * dW_U(l)        (f = U; analogous for f = R)
implemented by temporarily multiplying that family's A factor (dW = A B) by alpha in memory -- the trained scale s is
untouched (never applied twice), the preference is not renormalised, every non-selected multiplier stays 1, and the
original tensors are restored after each evaluation (no checkpoint is written). alpha = 1 reproduces the model exactly
(asserted).

Stage 1 (screen; all at the family's own vertex):
  U2 family, encoder M2, U2 vertex: arms B all adapted layers | C conv5 | D final linear | E conv5 + final | conv3 | conv4,
     alpha in {0, 0.25, 0.5, 0.75, 1.5} (+ the shared reference alpha = 1, evaluated once)
  controls (alpha in {0, 0.5, 1.5}, arms B, C, D, E): U1 family in M1 at the U1 vertex (factor U1); R family in M1 at the
     R vertex (factor R, one-shot is the informative measure)
  measured on the modality's stages conv1..5 / pre-norm / h / the factor's head / fused [h1; h2]: linear probes at k = 1,
  25 (10 draws) and full; MLP probe accuracy and I_LB at pre-norm and h (and conv3..5 when valid); geometry at h
  (pre-norm norm, effective rank, class margin, mean pairwise cosine, mean cosine to the unmodified h).
Selection (prespecified, VALIDATION split only): per U2 arm, the alpha maximising validation full-label linear U2 accuracy
  at h. An arm is PROMISING iff its selected alpha != 1 and held-out U2 at h >= reference + 2 pp (mean over seeds, same
  sign in 3/3) -- decided in the analysis; Stage 2 is run here for every arm's validation-selected alpha.
Stage 2 (selected alphas + reference): preferences R / U1 / U2 vertices, centroid, (.5,.25,.25), (.25,.5,.25), (.25,.25,.5),
  the R->U2 and U1->U2 paths (t = .25 / .5 / .75) and adapters off; factors R<-M1, R<-M2 (one-shot), U1<-M1, U2<-M2 (full).
MLP decoder conditioning: features standardised with TRAINING statistics and clipped to the training range per dimension
  (identical for every model); an estimate is marked invalid if validation CE is non-finite or I_LB < -0.1 bits.

    python3 steer_v2/exp32_adapter_strength_and_interference/adapter_strength.py --seed 42 --out <dir>
"""
import argparse
import contextlib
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
                os.path.join(HERE, "..", "exp07_final_benchmark"), os.path.join(HERE, "..", "exp31a_quality_audit")]
import common as C                                                   # noqa: E402
import quality_audit as Q                                            # noqa: E402
from probe_encoders import Imgs, probe, N_TRAIN, N_TEST              # noqa: E402
from lib.paths import PHASES                                         # noqa: E402

LAYERS = {"conv1": 0, "conv2": 3, "conv3": 6, "conv4": 8, "conv5": 10, "final": "final"}
ARMS = {"B_all": ["conv1", "conv2", "conv3", "conv4", "conv5", "final"], "C_conv5": ["conv5"], "D_final": ["final"],
        "E_conv5+final": ["conv5", "final"], "conv3": ["conv3"], "conv4": ["conv4"]}
N_CLS = {"R": 15, "U1": 10, "U2": 10}
FAM = {"U2": ("enc_m2", "u", "U2", "m2"), "U1": ("enc_m1", "u", "U1", "m1"), "R": ("enc_m1", "r", "R", "m1")}


def layer_module(enc, name):
    return enc.classifier if name == "final" else enc.features[LAYERS[name]]


@contextlib.contextmanager
def scaled(m, enc_key, fam, layers, alpha):
    """multiply the family's A factor of the selected layers by alpha (in memory), restore afterwards."""
    saved = []
    with torch.no_grad():
        for l in layers:
            mod = layer_module(m[enc_key], l)
            A = getattr(mod, f"A_{fam}")
            saved.append((A, A.detach().clone())); A.mul_(alpha)
    try:
        yield
    finally:
        with torch.no_grad():
            for A, v in saved:
                A.copy_(v)


def mlp_probe_clipped(Xtr, ytr, Xva, yva, Xev, yev, Xte, yte, n_cls, device):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Ztr = (Xtr - mu) / sd
    lo, hi = Ztr.min(0), Ztr.max(0)
    t = lambda X: torch.tensor(np.clip((X - mu) / sd, lo, hi), dtype=torch.float32, device=device)   # noqa: E731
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
        le, lt = net(zev), net(zte)
        ce = float(F.cross_entropy(le, torch.tensor(yev, device=device))) / math.log(2)
    p = np.bincount(yev) / len(yev); p = p[p > 0]
    I = float(-(p * np.log2(p)).sum()) - ce
    valid = math.isfinite(best[0]) and math.isfinite(ce) and I >= -0.1
    return dict(mlp_heldout=float((le.argmax(1).cpu().numpy() == yev).mean()), mlp_test=float((lt.argmax(1).cpu().numpy() == yte).mean()),
                I_LB=I if valid else None, I_LB_valid=valid)


def erank(X):
    Xc = X - X.mean(0); ev = np.clip(np.linalg.eigvalsh(Xc.T @ Xc / len(X)), 0, None); p = ev / ev.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def geom(Fe, Fref, mod, y, rng):
    X = Fe["heldout"][f"{mod}_h"]; Xr = Fref["heldout"][f"{mod}_h"]
    n = min(1500, len(X)); i = rng.choice(len(X), n, replace=False); S = X[i] @ X[i].T; iu = np.triu_indices(n, 1); same = (y[i][:, None] == y[i][None])[iu]
    return dict(prenorm=float(np.linalg.norm(Fe["heldout"][f"{mod}_pre"], axis=1).mean()), erank=erank(X), margin=float(S[iu][same].mean() - S[iu][~same].mean()),
                mean_pair_cos=float(S[iu].mean()), cos_to_reference=float((X * Xr).sum(1).mean()))


def eval_stage1(M, X, lab, fam, lam, device, n_jobs, full_mlp, rng, Fref=None):
    enc_key, _, fac, mod = FAM[fam]
    Fe = Q.extract("D", M, X, lam, device)
    reps = [r for r in Fe["train"] if r.startswith(mod + "_")] + ["fused"]
    reps = [r for r in reps if not (r.endswith("head_r") and fac != "R") and not (r.endswith("head_u") and fac == "R")]
    jobs, meta = [], []
    for rep in reps:
        tests = {s: (Fe[s][rep], lab[s][fac]) for s in ("test", "heldout")}
        args = (Fe["train"][rep], lab["train"][fac], Fe["val"][rep], lab["val"][fac], tests)
        for k, nd in ((1, 10), (25, 10), (0, 1)):
            for d in (range(42, 42 + nd) if k else [None]):
                jobs.append(delayed(probe)(*args, k=k, draw=d, n_cls=N_CLS[fac])); meta.append(dict(rep=rep, k=k, draw=d))
    out = Parallel(n_jobs=n_jobs, prefer="threads")(jobs)
    rows = [dict(mm, factor=fac, val=o["val"], heldout=o["heldout"], test=o["test"]) for mm, o in zip(meta, out)]
    mlp = {}
    for rep in ([f"{mod}_conv3", f"{mod}_conv4", f"{mod}_conv5", f"{mod}_pre", f"{mod}_h"] if full_mlp else [f"{mod}_h"]):
        mlp[rep] = mlp_probe_clipped(Fe["train"][rep], lab["train"][fac], Fe["val"][rep], lab["val"][fac], Fe["heldout"][rep], lab["heldout"][fac],
                                     Fe["test"][rep], lab["test"][fac], N_CLS[fac], device)
    g = geom(Fe, Fref or Fe, mod, lab["heldout"][fac], rng)
    return rows, mlp, g, Fe


def eval_stage2(M, X, lab, device, n_jobs):
    P = {"R": C.PREFS["R"], "U1": C.PREFS["U1"], "U2": C.PREFS["U2"], "C": C.PREFS["C"], "Rh": (0.5, 0.25, 0.25), "U1h": (0.25, 0.5, 0.25),
         "U2h": (0.25, 0.25, 0.5), "off": None}
    for t in (0.25, 0.5, 0.75):
        P[f"R->U2@{t}"] = (1 - t, 0.0, t); P[f"U1->U2@{t}"] = (0.0, 1 - t, t)
    res = {}
    for name, lam in P.items():
        if lam is None:
            with torch.no_grad():
                saved = [(p, p.detach().clone()) for e in ("enc_m1", "enc_m2") for n, p in M[e].named_parameters() if n.split(".")[-1] in ("A_r", "A_u")]
                for p, _ in saved:
                    p.zero_()
            Fe = Q.extract("D", M, X, (1 / 3, 1 / 3, 1 / 3), device)
            with torch.no_grad():
                for p, v in saved:
                    p.copy_(v)
        else:
            Fe = Q.extract("D", M, X, lam, device)
        jobs, meta = [], []
        for rep, fac, k, nd in (("m1_h", "R", 1, 10), ("m2_h", "R", 1, 10), ("m1_h", "U1", 0, 1), ("m2_h", "U2", 0, 1)):
            tests = {s: (Fe[s][rep], lab[s][fac]) for s in ("test", "heldout")}
            args = (Fe["train"][rep], lab["train"][fac], Fe["val"][rep], lab["val"][fac], tests)
            for d in (range(42, 42 + nd) if k else [None]):
                jobs.append(delayed(probe)(*args, k=k, draw=d, n_cls=N_CLS[fac])); meta.append((rep, fac, k))
        out = Parallel(n_jobs=n_jobs, prefer="threads")(jobs)
        agg = {}
        for (rep, fac, k), o in zip(meta, out):
            agg.setdefault(f"{fac}<-{rep[:2]}", []).append((o["heldout"], o["test"]))
        res[name] = {k_: dict(heldout=float(np.mean([a for a, _ in v])), test=float(np.mean([b for _, b in v]))) for k_, v in agg.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-jobs", type=int, default=14); ap.add_argument("--n-train", type=int, default=None); ap.add_argument("--ckpt-root", default=None)
    ap.add_argument("--quick", action="store_true", help="smoke test: one arm, two alphas")
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, f"D_s{a.seed}.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {"stage1": {}, "stage2": {}}
    root = a.ckpt_root or str(PHASES["exp29"].parent / "checkpoints")
    M, cfg = C.load(os.path.join(root, f"exp27_cond_d9600unifullexcl_s{a.seed}" if not a.ckpt_root else os.listdir(root)[0]), "cwes", a.device)
    for v in M.values():
        v.eval()
    recs = json.load(open(os.path.join(C.DATA, "metadata.json"))); held = json.load(open(os.path.join(C.DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if a.n_train:
        split = {s: v[:a.n_train] for s, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in N_CLS} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(DataLoader(Imgs(C.DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    rng = np.random.default_rng(0)
    vert = {"U2": C.PREFS["U2"], "U1": C.PREFS["U1"], "R": C.PREFS["R"]}
    plan = [("U2", arm, al) for arm in ARMS for al in (0.0, 0.25, 0.5, 0.75, 1.5)]
    plan += [(f, arm, al) for f in ("U1", "R") for arm in ("B_all", "C_conv5", "D_final", "E_conv5+final") for al in (0.0, 0.5, 1.5)]
    if a.quick:
        plan = [("U2", "C_conv5", 0.0)]
    refs = {}
    for fam in ("U2", "U1", "R"):                                     # the shared reference (alpha = 1) per family, once
        key = f"{fam}|reference|1.0"
        rows, mlp, g, Fe = eval_stage1(M, X, lab, fam, vert[fam], a.device, a.n_jobs, fam == "U2", rng)
        refs[fam] = Fe
        with scaled(M, FAM[fam][0], FAM[fam][1], ARMS["B_all"], 1.0):      # alpha = 1 must reproduce the model exactly
            Fe1 = Q.extract("D", M, {"val": X["val"]}, vert[fam], a.device)
        assert np.allclose(Fe1["val"][f"{FAM[fam][3]}_h"], Fe["val"][f"{FAM[fam][3]}_h"], atol=1e-5), "alpha = 1 does not reproduce the model"
        res["stage1"][key] = dict(family=fam, arm="reference", alpha=1.0, rows=rows, mlp=mlp, geom=g)
        print(f"{key:30s} {time.time() - t0:6.0f}s", flush=True)
    for fam, arm, al in plan:
        key = f"{fam}|{arm}|{al}"
        if key in res["stage1"]:
            continue
        with scaled(M, FAM[fam][0], FAM[fam][1], ARMS[arm], al):
            rows, mlp, g, _ = eval_stage1(M, X, lab, fam, vert[fam], a.device, a.n_jobs, fam == "U2", rng, Fref=refs[fam])
        res["stage1"][key] = dict(family=fam, arm=arm, alpha=al, rows=rows, mlp=mlp, geom=g)
        json.dump(res, open(fp, "w"), default=float)
        print(f"{key:30s} {time.time() - t0:6.0f}s", flush=True)
    # validation-only selection of alpha per U2 arm, then Stage 2 for those and the reference
    def val_h(key):
        r = [x for x in res["stage1"][key]["rows"] if x["rep"] == "m2_h" and x["k"] == 0]
        return r[0]["val"] if r else -1
    sel = {"reference": 1.0}
    for arm in ARMS:
        cands = [(val_h(f"U2|{arm}|{al}") if al != 1.0 else val_h("U2|reference|1.0"), al) for al in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
                 if al == 1.0 or f"U2|{arm}|{al}" in res["stage1"]]
        sel[arm] = max(cands)[1]
    res["selected_alpha_validation"] = sel
    for arm, al in sel.items():
        key = f"{arm}|{al}"
        if key in res["stage2"] or (arm != "reference" and al == 1.0 and "reference|1.0" in res["stage2"]):
            continue
        with scaled(M, "enc_m2", "u", ARMS.get(arm, []), al):
            res["stage2"][key] = eval_stage2(M, X, lab, a.device, a.n_jobs)
        json.dump(res, open(fp, "w"), default=float)
        print(f"stage2 {key:24s} {time.time() - t0:6.0f}s", flush=True)
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w"), default=float)
    print("->", fp)


if __name__ == "__main__":
    main()
