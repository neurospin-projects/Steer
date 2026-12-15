"""Exp28 phase 1-2 (inference only, frozen trained checkpoints): the complete preference-response, information and
adapter-mechanism diagnostics of one conditional STEER V2 checkpoint. No encoder is trained or modified.

An EVALUATION POINT is a pair of LoRA coefficient pairs, M1 (w_R, w_U) and M2 (w_R, w_U). A preference lambda maps to
M1 (l_R, l_U1), M2 (l_R, l_U2) (common.mix); adapter ablations are other coefficient pairs:
  preferences  the 15-point simplex grid (side 4, every vertex, edge point and interior point), the centroid, and the
               off-grid points of the three ratio paths (l_f = 0.25 / 0.75, the other two equal): 22 points + adapters off
  ablations    strength sweep s in {0.25, 0.5, 1, 1.5}: R adapters only (s, 0), U adapters only (0, s), both (s, s);
               at 7 mixed preferences: U adapters removed (l_R, 0) and R adapters removed (0, l_U) WITHOUT renormalising,
               and separately RENORMALISED (the removed coefficient's mass given to the remaining family)
For every point (held-out 3000 = evaluation, small test 200 = second evaluation set, 2,400 training labels, 200 val):
  accuracy     probe_encoders.probe = the Exp08/09/27 protocol (StandardScaler + logistic regression, C on validation,
               k-shot draws 42..51 from label-only subsampling, identical for every model and point)
               encoder h: R<-M1, R<-M2, R<-[h1;h2], R<-fused head R^ = norm((r1+r2)/2), U1<-M1, U2<-M2 at k = 1, 25, full;
               heads r1, r2 (R), u1 (U1), u2 (U2) at k = 1 and full; controls U2<-M1, U1<-M2 (full)
               (ablation points: the primary encoder tasks at k = 1 and full)
  information  I_LB(Y; Z) = H(Y) - held-out cross-entropy (bits) of a probabilistic decoder fitted on the 2,400 training
               labels; linear (softmax regression) and nonlinear (MLP 256 ReLU) decoders, identical architecture and budget
               at every point, weight decay selected on validation cross-entropy; conditional I_LB(Y; Z | C) = H(Y | C) -
               CE of a decoder on [Z, onehot(C)]; held-out bootstrap 95 % interval (1,000 resamples).
               Targets: R<-M1, R<-M2, R<-[h1;h2], U1<-M1, U2<-M2, U1<-M1 | R, U2<-M2 | R, R<-M1 | U1, R<-M2 | U2
               (ablation points: R<-M1, R<-M2, U1<-M1, U2<-M2)
  geometry     per modality: class margin (mean cos same class - different class) and between-class variance share for
               every applicable factor, total variance, effective rank exp(H(eigenvalues)), mean pairwise cosine and
               distance, raw pre-normalisation norm (mean, sd), mean cos(h, h_off) per image, linear CKA to adapters off
  transfer     full linear probe fitted at point p, applied to held-out features at point q, p, q in {R, U1, U2, C, off}
LAYERS (points R, U1, U2, C, off): after conv1..conv5 (post-ReLU, adaptive average pool 2 x 2 at every point, so the
dimension is fixed within a layer), the final linear layer before normalisation, h, and the heads; full linear probe
for R and the modality's unique factor, linear CKA to adapters off at the same layer, effective rank, mean activation
norm. PARAMETERS: per adapted layer and family, ||scale * A B||_F / ||W||_F.

    python3 steer_v2/exp28_steer_v2_reference/simplex_diagnostics.py --ckpt <dir> --which cwes --out <dir>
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
from PIL import Image
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"),
                os.path.join(HERE, "..", "exp11_adapter_placement")]
from common import DATA, PREFS, load, mix, reference_embeddings, lam_key            # noqa: E402
from probe_encoders import Imgs, probe, CS, N_TRAIN, N_TEST                         # noqa: E402
from pareto_ssl.datasets import _EVAL                                               # noqa: E402
from multilora import LoRADualConv                                                  # noqa: E402
from sklearn.linear_model import LogisticRegression                                 # noqa: E402
from sklearn.preprocessing import StandardScaler                                    # noqa: E402

RELU_IDX = {1: "conv1", 4: "conv2", 7: "conv3", 9: "conv4", 11: "conv5"}
N_CLS = {"R": 15, "U1": 10, "U2": 10}
GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(4, -1, -1) for j in range(4 - i, -1, -1)]
RATIO = {f: [tuple(t if g == f else (1 - t) / 2 for g in range(3)) for t in (0.25, 0.75)] for f in range(3)}
MIXED = [PREFS["C"], (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
STRENGTHS = (0.25, 0.5, 1.0, 1.5)


DENSE = [(i / 8, j / 8, (8 - i - j) / 8) for i in range(8, -1, -1) for j in range(8 - i, -1, -1)] + \
        [tuple(v if g == f else (1 - v) / 2 for g in range(3)) for f in range(3) for v in (0.9, 0.8)]


def points(dense=False):
    """{name: dict(kind, lam, c1=(wr, wu), c2=(wr, wu))} -- every evaluation point, deduplicated by coefficients.
    dense (exp29 ablation D1): also the side-8 simplex grid (45 points) and near-vertex points (0.9 / 0.8 on one coordinate)."""
    P = {}

    def add(name, kind, lam, c1, c2, **kw):
        key = (round(c1[0], 6), round(c1[1], 6), round(c2[0], 6), round(c2[1], 6))
        for v in P.values():
            if v["key"] == key:
                v["aliases"].append(name)
                return
        P[name] = dict(kind=kind, lam=lam, c1=c1, c2=c2, key=key, aliases=[], **kw)
    for lam in GRID + [PREFS["C"]] + RATIO[0] + RATIO[1] + RATIO[2]:
        c1, c2 = mix(lam)
        add(lam_key(lam), "pref", list(lam), c1, c2)
    add("adapter_off", "off", None, (0.0, 0.0), (0.0, 0.0))
    if dense:
        for lam in DENSE:
            c1, c2 = mix(lam)
            add(lam_key(lam), "dense", list(lam), c1, c2)
    for s in STRENGTHS:
        add(f"Ronly@{s:g}", "strength", None, (s, 0.0), (s, 0.0), family="R", strength=s)
        add(f"Uonly@{s:g}", "strength", None, (0.0, s), (0.0, s), family="U", strength=s)
        add(f"both@{s:g}", "strength", None, (s, s), (s, s), family="both", strength=s)
    for lam in MIXED:
        (r1, u1), (r2, u2) = mix(lam)
        k = lam_key(lam)
        add(f"noU@{k}", "ablate", list(lam), (r1, 0.0), (r2, 0.0), removed="U", renorm=False)
        add(f"noR@{k}", "ablate", list(lam), (0.0, u1), (0.0, u2), removed="R", renorm=False)
        add(f"noU_rn@{k}", "ablate", list(lam), (r1 + u1, 0.0), (r2 + u2, 0.0), removed="U", renorm=True)
        add(f"noR_rn@{k}", "ablate", list(lam), (0.0, r1 + u1), (0.0, r2 + u2), removed="R", renorm=True)
    return P


LAYER_POINTS = [lam_key(PREFS[n]) for n in ("R", "U1", "U2", "C")] + ["adapter_off"]
TRANSFER_POINTS = LAYER_POINTS


@torch.no_grad()
def forward(enc, x, wr, wu, layers=False):
    """The encoder at coefficients (wr, wu): identical to MultiLoRAAlexNet.head_mix_from_feat(feat(x), wr, wu);
    a plain encoder (exp29 plain specialists) ignores (wr, wu)."""
    out = {}
    for j, mod in enumerate(enc.features):
        x = mod.forward_mix(x, wr, wu) if isinstance(mod, LoRADualConv) else mod(x)
        if layers and j in RELU_IDX:
            out[RELU_IDX[j]] = F.adaptive_avg_pool2d(x, 2).flatten(1)
    xf = torch.flatten(enc.avgpool(x), 1)
    pre = enc.classifier.forward_mix(xf, wr, wu) if hasattr(enc.classifier, "forward_mix") else enc.classifier(xf)
    out["prenorm"] = pre
    out["h"] = F.normalize(pre, dim=-1)
    return out


@torch.no_grad()
def represent(m, X, c1, c2, device, layers=False, bs=500):
    """X: {split: (imgs_m1, imgs_m2)} on CPU -> {split: {rep: tensor(cpu)}}."""
    R = {}
    for s, (x1, x2) in X.items():
        acc = {}
        for i in range(0, len(x1), bs):
            o1 = forward(m["enc_m1"], x1[i:i + bs].to(device), *c1, layers)
            o2 = forward(m["enc_m2"], x2[i:i + bs].to(device), *c2, layers)
            r1, r2, u1, u2 = m["proj_r1"](o1["h"]), m["proj_r2"](o2["h"]), m["proj_u1"](o1["h"]), m["proj_u2"](o2["h"])
            d = {"m1": o1["h"], "m2": o2["h"], "cat": torch.cat([o1["h"], o2["h"]], 1), "fusedR": F.normalize((r1 + r2) / 2, dim=-1),
                 "r1": r1, "r2": r2, "u1": u1, "u2": u2, "pre_m1": o1["prenorm"], "pre_m2": o2["prenorm"]}
            if layers:
                for k in RELU_IDX.values():
                    d[f"m1_{k}"], d[f"m2_{k}"] = o1[k], o2[k]
            for k, v in d.items():
                acc.setdefault(k, []).append(v.float().cpu())
        R[s] = {k: torch.cat(v).numpy() for k, v in acc.items()}
    return R


def fit_full(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(sc.transform(Xtr), ytr)
        v = clf.score(sc.transform(Xva), yva)
        if best is None or v > best[0]:
            best = (v, sc, clf)
    return best[1], best[2]


def acc_jobs(Fe, lab, tasks):
    """tasks: [(rep, factor, ks)] -> joblib jobs of probe_encoders.probe (the reported protocol)."""
    jobs, meta = [], []
    for rep, f, ks in tasks:
        tests = {s: (Fe[s][rep], lab[s][f]) for s in ("test", "heldout")}
        args = (Fe["train"][rep], lab["train"][f], Fe["val"][rep], lab["val"][f], tests)
        for k in ks:
            for d in (range(42, 52) if k else [None]):
                jobs.append(delayed(probe)(*args, k=k, draw=d, n_cls=N_CLS[f]))
                meta.append(dict(rep=rep, factor=f, k=k, draw=d))
    return jobs, meta


def entropy_bits(y, c=None):
    if c is None:
        p = np.bincount(y) / len(y); p = p[p > 0]
        return float(-(p * np.log2(p)).sum())
    return float(sum((c == v).mean() * entropy_bits(y[c == v]) for v in np.unique(c)))


def decoder_info(Xtr, ytr, Xva, yva, Xev, yev, n_cls, kind, device, ctr=None, cva=None, cev=None, n_c=None):
    """Held-out cross-entropy (bits per sample) of a probabilistic decoder; weight decay selected on validation CE."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    def prep(X, c):
        z = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
        if c is not None:
            z = torch.cat([z, F.one_hot(torch.tensor(c, device=device), n_c).float()], 1)
        return z
    ztr, zva, zev = prep(Xtr, ctr), prep(Xva, cva), prep(Xev, cev)
    ttr, tva, tev = (torch.tensor(v, device=device) for v in (ytr, yva, yev))
    best = None
    for wd in (1e-4, 1e-3, 1e-2, 1e-1):
        torch.manual_seed(0)
        d = ztr.shape[1]
        net = (torch.nn.Linear(d, n_cls) if kind == "linear" else
               torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Linear(256, n_cls))).to(device)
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
            best = (bv, wd, net, bst)
    net = best[2]; net.load_state_dict(best[3])
    with torch.no_grad():
        nll = F.cross_entropy(net(zev), tev, reduction="none").cpu().numpy() / math.log(2)
    return nll, best[1]


def info_rows(Fe, lab, targets, device, rng):
    rows = []
    for rep, f, cond in targets:
        c = {s: (lab[s][cond] if cond else None) for s in lab}
        H = entropy_bits(lab["heldout"][f], c["heldout"])
        for kind in ("linear", "mlp"):
            nll, wd = decoder_info(Fe["train"][rep], lab["train"][f], Fe["val"][rep], lab["val"][f], Fe["heldout"][rep], lab["heldout"][f],
                                   N_CLS[f], kind, device, c["train"], c["val"], c["heldout"], N_CLS[cond] if cond else None)
            bs = np.array([nll[rng.integers(0, len(nll), len(nll))].mean() for _ in range(1000)])
            rows.append(dict(rep=rep, factor=f, cond=cond, decoder=kind, H=H, I_LB=H - float(nll.mean()), lo=H - float(np.percentile(bs, 97.5)),
                             hi=H - float(np.percentile(bs, 2.5)), wd=wd, ce=float(nll.mean())))
    return rows


def erank(X):
    Xc = X - X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(Xc.T @ Xc / len(X)), 0, None)
    p = ev / ev.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum())), float(ev.sum())


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def class_geom(X, y, rng):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    i = rng.choice(len(Xn), min(1500, len(Xn)), replace=False)
    S = Xn[i] @ Xn[i].T; iu = np.triu_indices(len(i), 1); same = (y[i][:, None] == y[i][None])[iu]
    g = Xn.mean(0)
    sb = sum((y == c).sum() * ((Xn[y == c].mean(0) - g) ** 2).sum() for c in np.unique(y))
    return dict(margin=float(S[iu][same].mean() - S[iu][~same].mean()), between_share=float(sb / ((Xn - g) ** 2).sum()))


def geometry(Fe, Foff, lab, rng):
    out = {}
    ev = Fe["heldout"]; off = Foff["heldout"]; y = lab["heldout"]
    for mod, facs in (("m1", ("R", "U1")), ("m2", ("R", "U2"))):
        X = ev[mod]
        er, tv = erank(X)
        n = min(1500, len(X)); i = rng.choice(len(X), n, replace=False); S = X[i] @ X[i].T; iu = np.triu_indices(n, 1)
        pre = np.linalg.norm(ev[f"pre_{mod}"], axis=1)
        out[mod] = dict(erank=er, total_var=tv, mean_pair_cos=float(S[iu].mean()), mean_pair_dist=float(np.sqrt(np.clip(2 - 2 * S[iu], 0, None)).mean()),
                        prenorm_mean=float(pre.mean()), prenorm_sd=float(pre.std()), cos_to_off=float((X * off[mod]).sum(1).mean()),
                        cka_to_off=cka(X, off[mod]), classes={f: class_geom(X, y[f], rng) for f in facs})
    return out


def adapter_norms(m):
    out = {}
    if not hasattr(m["enc_m1"].classifier, "A_r"):
        return out
    for e in ("enc_m1", "enc_m2"):
        enc = m[e]
        for j, mod in enumerate(enc.features):
            if isinstance(mod, LoRADualConv):
                W = mod.conv.weight
                out[f"{e}/conv@{j}"] = {fam: float((mod.scale * (getattr(mod, f"A_{fam}") @ getattr(mod, f"B_{fam}"))).norm() / W.norm()) for fam in ("r", "u")}
        c = enc.classifier
        out[f"{e}/final"] = {fam: float((c.scale * (getattr(c, f"A_{fam}") @ getattr(c, f"B_{fam}"))).norm() / c.linear.weight.norm()) for fam in ("r", "u")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--which", default="cwes"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=None, help="evaluate only these point names (smoke test)")
    ap.add_argument("--n-train", type=int, default=None, help="smoke test: subsample splits")
    ap.add_argument("--dense", action="store_true", help="exp29 D1: add the side-8 grid and near-vertex points (cond only)")
    a = ap.parse_args()
    t0 = time.time()
    m, cfg = load(a.ckpt, a.which, a.device)
    arm = cfg["arm"]
    assert (cfg.get("placement") in ("all", "final") and arm in ("cond", "fixed")) or arm == "off", "LoRA checkpoints (cond / fixed) or plain models (off)"
    tag = f"{cfg['name']}_{a.which}"
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{tag}.json")
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    # restoration: our forward must reproduce the embeddings written at training (and MultiLoRAAlexNet's own path)
    r16 = recs[N_TRAIN:N_TRAIN + 16]
    x1 = torch.stack([_EVAL(Image.open(os.path.join(DATA, r["M1_path"])).convert("RGB")) for r in r16]).to(a.device)
    x2 = torch.stack([_EVAL(Image.open(os.path.join(DATA, r["M2_path"])).convert("RGB")) for r in r16]).to(a.device)
    ref_p = os.path.join(a.ckpt, f"ref_{a.which}.pt")
    diag = dict(tag=tag, which=a.which, seed=cfg["seed"], lora_scale_cfg=cfg["lora_alpha"] / cfg["lora_rank"],
                lora_scale_loaded=getattr(m["enc_m1"].classifier, "scale", None), arm=arm, train_lam=cfg.get("train_lam"), loaded_epoch=cfg.get(f"{a.which}_epoch", cfg.get("best_epoch") if a.which == "best" else cfg.get("epochs")))
    now = reference_embeddings(m, x1, x2)
    if os.path.exists(ref_p):
        ref = torch.load(ref_p)
        diag["restore_max_abs_diff"] = max(float((ref[k][i] - now[k][i]).abs().max()) for k in ref for i in (0, 1))
        assert diag["restore_max_abs_diff"] < 1e-4, diag
    mine = max(float((forward(m["enc_m1" if i == 0 else "enc_m2"], (x1, x2)[i], *mix(PREFS[k])[i])["h"].cpu() - now[k][i]).abs().max())
               for k in now for i in (0, 1))
    diag["forward_vs_model_max_abs_diff"] = mine
    assert mine < 1e-5, f"diagnostic forward differs from the model's forward: {mine}"
    assert arm == "off" or abs(diag["lora_scale_loaded"] - diag["lora_scale_cfg"]) < 1e-9
    print(json.dumps(diag), flush=True)

    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if a.n_train:
        split = {s: v[:a.n_train] for s, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(DataLoader(Imgs(DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    P = points(dense=a.dense and arm == "cond")
    if arm != "cond":                          # a specialist is evaluated at its own fixed preference (+ adapters off if it has adapters)
        own = lam_key(tuple(cfg["train_lam"]))
        P = {k: v for k, v in P.items() if k == own or (arm == "fixed" and k == "adapter_off")}
        assert own in P, own
    if a.only:
        P = {k: v for k, v in P.items() if k in a.only or k == "adapter_off"}
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    res["diag"] = diag; res["points"] = {k: {kk: vv for kk, vv in v.items() if kk != "key"} for k, v in P.items()}
    res["adapter_norms"] = adapter_norms(m)
    res.setdefault("acc", {}); res.setdefault("info", {}); res.setdefault("geom", {}); res.setdefault("layers", {}); res.setdefault("transfer", {})
    rng = np.random.default_rng(0)
    Foff = represent(m, X, (0.0, 0.0), (0.0, 0.0), a.device, layers=True)
    Fkeep = {}
    order = [k for k in ("adapter_off",) if k in P] + [k for k in P if k != "adapter_off"]
    for name in order:
        p = P[name]
        if name in res["acc"] and name in res["info"] and (name not in LAYER_POINTS or name in res["layers"]):
            if name in TRANSFER_POINTS and not res["transfer"]:
                Fe = Foff if name == "adapter_off" else represent(m, X, p["c1"], p["c2"], a.device)
                Fkeep[name] = {s: {r: Fe[s][r] for r in ("m1", "m2")} for s in ("train", "val", "heldout")}
            continue                                                 # resumed job: point already done
        layers = name in LAYER_POINTS
        Fe = Foff if name == "adapter_off" else represent(m, X, p["c1"], p["c2"], a.device, layers=layers)
        pref = p["kind"] in ("pref", "off", "dense")
        enc_tasks = [("m1", "R"), ("m2", "R"), ("m1", "U1"), ("m2", "U2")] + ([("cat", "R"), ("fusedR", "R")] if pref else [])
        ks = (1, 25, 0) if pref else (1, 0)
        tasks = [(r, f, ks) for r, f in enc_tasks]
        if pref:
            tasks += [(r, f, (1, 0)) for r, f in (("r1", "R"), ("r2", "R"), ("u1", "U1"), ("u2", "U2"))]
            tasks += [(r, f, (0,)) for r, f in (("m1", "U2"), ("m2", "U1"))]
            tasks += [(r, f, (0,)) for r, f in (("u1", "R"), ("u2", "R"), ("r1", "U1"), ("r2", "U2"))]   # exp29: cross-head accessibility
        jobs, meta = acc_jobs(Fe, lab, tasks)
        out = Parallel(n_jobs=a.n_jobs, prefer="threads")(jobs)     # threads: no per-worker re-import of the environment
        res["acc"][name] = [dict(mm, **{k: v for k, v in o.items() if k != "confusion"}) for mm, o in zip(meta, out)]
        tg = [("m1", "R", None), ("m2", "R", None), ("m1", "U1", None), ("m2", "U2", None)]
        if p["kind"] in ("pref", "off"):
            tg += [("cat", "R", None), ("m1", "U1", "R"), ("m2", "U2", "R"), ("m1", "R", "U1"), ("m2", "R", "U2")]
        res["info"][name] = info_rows(Fe, lab, tg, a.device, rng)
        res["geom"][name] = geometry(Fe, Foff, lab, rng)
        if layers:
            Ls = {}
            for mod, facs in (("m1", ("R", "U1")), ("m2", ("R", "U2"))):
                for lay in [f"{mod}_{k}" for k in RELU_IDX.values()] + [f"pre_{mod}", mod] + (["r1", "u1"] if mod == "m1" else ["r2", "u2"]):
                    er, _ = erank(Fe["heldout"][lay])
                    ent = dict(erank=er, cka_to_off=cka(Fe["heldout"][lay], Foff["heldout"][lay]),
                               act_norm=float(np.linalg.norm(Fe["heldout"][lay], axis=1).mean()), dim=int(Fe["heldout"][lay].shape[1]))
                    for f in facs:
                        tests = {s: (Fe[s][lay], lab[s][f]) for s in ("test", "heldout")}
                        r_ = probe(Fe["train"][lay], lab["train"][f], Fe["val"][lay], lab["val"][f], tests, k=0, n_cls=N_CLS[f])
                        ent[f] = {k: v for k, v in r_.items() if k != "confusion"}
                    Ls[lay] = ent
            res["layers"][name] = Ls
        if name in TRANSFER_POINTS:
            Fkeep[name] = {s: {r: Fe[s][r] for r in ("m1", "m2")} for s in ("train", "val", "heldout")}
        print(f"{name:28s} {time.time() - t0:7.0f}s  " + "  ".join(
            f"{r['rep']}:{r['factor']} {100*r['heldout']:.1f}" for r in res["acc"][name] if r["k"] == 0 and r["rep"] in ("m1", "m2")), flush=True)
        json.dump(res, open(fp, "w"), default=float)
    if len(Fkeep) == len(TRANSFER_POINTS) and not res["transfer"]:
        for rep, f in (("m1", "R"), ("m2", "R"), ("m1", "U1"), ("m2", "U2")):
            for p_ in TRANSFER_POINTS:
                sc, clf = fit_full(Fkeep[p_]["train"][rep], lab["train"][f], Fkeep[p_]["val"][rep], lab["val"][f])
                for q in TRANSFER_POINTS:
                    res["transfer"][f"{rep}|{f}|{p_}|{q}"] = float(clf.score(sc.transform(Fkeep[q]["heldout"][rep]), lab["heldout"][f]))
        json.dump(res, open(fp, "w"), default=float)
    res["diag"]["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w"), default=float)
    print("->", fp, f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
