"""STEER-FactorCL-C1 mechanistic monitoring at ONE checkpoint (0 / 10 / 30 / 50 / 100 %): is the online critic reliable, and does
the SSL representation itself lose the redundant information (not only the dedicated CLUB heads)?

At the R / U1 / U2 / centroid preferences, on held-out images (B = 128 matched evaluation pairs):
  online      the saved C1 critics club_1 on (fc_u1(u1), fc_r2(r2)) and club_2 on (fc_u2(u2), fc_r1(r1)): AUC, CLUB estimate, InfoNCE vs floor
  refit       a fresh critic fitted on frozen TRAIN dedicated-head features (within-preference, Adam 1e-4, --steps): same metrics,
              and cos / norm ratio of d CLUB / d input between online and refit critics
  ssl_dep     TRUE dependence of the SSL representations, bypassing the dedicated heads: fresh critics on (u1, r2), (u2, r1) [cross-modal]
              and (u1, r1), (u2, r2) [within-modal]: AUC and CLUB estimate (hiding check: a drop on the dedicated heads with unchanged
              ssl_dep means the heads hide the information instead of the representation losing it)
  leakage     linear probes (train -> held-out) of shape / deformation / texture from u1, u2, r1, r2, h1, h2; effective rank of u1, u2
    python3 steer_v2/exp42_factorcl/mon42.py --run exp42_cond_fclc1_s42 --which ep020 --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"), os.path.join(HERE, "..", "exp40_fast_club"),
                os.path.join(HERE, "..", "exp11_adapter_placement")]
from common import load, trunk, head, mix, DATA                   # noqa: E402
from probe_encoders import Imgs, probe, N_TRAIN, N_TEST           # noqa: E402
from lib.paths import PHASES                                      # noqa: E402
from pareto_ssl.factorcl import CLUBInfoNCECritic                 # noqa: E402
import fast40 as F40                                              # noqa: E402

PTS = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3)}
FACT = ("R", "U1", "U2")


@torch.no_grad()
def feats(m, X, lam, dev, bs=500):
    (a, b), (c, d) = mix(lam); o = {}
    for i in range(0, len(X[0]), bs):
        h1 = head(m["enc_m1"], trunk(m["enc_m1"], X[0][i:i + bs].to(dev)), a, b); h2 = head(m["enc_m2"], trunk(m["enc_m2"], X[1][i:i + bs].to(dev)), c, d)
        u1, u2, r1, r2 = m["proj_u1"](h1), m["proj_u2"](h2), m["proj_r1"](h1), m["proj_r2"](h2)
        D = dict(h1=h1, h2=h2, u1=u1, u2=u2, r1=r1, r2=r2)
        if "fc_u1" in m:
            D.update(cu1=m["fc_u1"](u1), cr2=m["fc_r2"](r2), cu2=m["fc_u2"](u2), cr1=m["fc_r1"](r1))
        for k, v in D.items():
            o.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in o.items()}


def crit_metrics(c, X, Y, B, gen, dev):
    from sklearn.metrics import roc_auc_score
    acc = {"auc": [], "club": [], "infonce": []}
    with torch.no_grad():
        for _ in range(6):
            idx = torch.randint(0, len(X), (B,), generator=gen).to(dev)
            T_ = F40.club_grid(c, X[idx], Y[idx]); pos = T_.diagonal(); neg = T_[~torch.eye(B, dtype=torch.bool, device=dev)]
            acc["club"].append(float(pos.mean() - T_.mean())); acc["infonce"].append(float(-(pos.mean() - (T_.logsumexp(1).mean() - np.log(B)))))
            sel = torch.randperm(len(neg), generator=gen)[:20 * B]
            acc["auc"].append(float(roc_auc_score(np.r_[np.ones(B), np.zeros(len(sel))], np.r_[pos.cpu().numpy(), neg[sel].cpu().numpy()])))
    return {k: float(np.mean(v)) for k, v in acc.items()} | {"infonce_floor": float(-np.log(B))}


def fit(Xtr, Ytr, steps, B, dev, seed, lr=1e-4):
    torch.manual_seed(seed); c = CLUBInfoNCECritic(Xtr.shape[1], Ytr.shape[1], 512, 1, "relu").to(dev); o = torch.optim.Adam(c.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(Xtr), (B,), generator=g).to(dev); o.zero_grad(); F40.club_learning_loss(c, Xtr[idx], Ytr[idx], True).backward(); o.step()
    return c


def grad_x(c, X, Y):
    x = X.clone().requires_grad_(); g, = torch.autograd.grad(F40.club_estimate(c, x, Y, True), x); return g.flatten()


def erank(Z):
    s = torch.linalg.svdvals(Z - Z.mean(0)); p = s / s.sum(); return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--which", default="final"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--n-train", type=int, default=2400); ap.add_argument("--n-held", type=int, default=1000)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true"); a = ap.parse_args(); dev = a.device; B = 128
    if a.small:
        a.steps, a.n_train, a.n_held = 20, 512, 512
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run)
    m, cfg = load(ck, a.which, dev)
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    sp = {"train": recs[:a.n_train], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "held": held[:a.n_held]}
    X = {s: tuple(torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, k), batch_size=250, num_workers=8))) for k in ("M1_path", "M2_path")) for s, rr in sp.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in FACT} for s, rr in sp.items()}
    pts = PTS if cfg.get("arm") == "cond" else {"pinned": tuple(cfg.get("train_lam") or PTS["C"])}
    out = dict(run=a.run, which=a.which, fcl=bool(cfg.get("fcl_c1")), points={})
    gen = torch.Generator().manual_seed(0)
    for pn, lam in pts.items():
        Ftr, Fho, Fva = feats(m, X["train"], lam, dev), feats(m, X["held"], lam, dev), feats(m, X["val"], lam, dev)
        po = {}
        if out["fcl"]:
            for nm, crit, xk, yk in (("C12", "club_1", "cu1", "cr2"), ("C21", "club_2", "cu2", "cr1")):
                on = crit_metrics(m[crit], Fho[xk], Fho[yk], B, gen, dev)
                ref = fit(Ftr[xk], Ftr[yk], a.steps, B, dev, 7)
                rf = crit_metrics(ref, Fho[xk], Fho[yk], B, gen, dev)
                gi = torch.arange(B, device=dev); go, gr = grad_x(m[crit], Fho[xk][gi], Fho[yk][gi]), grad_x(ref, Fho[xk][gi], Fho[yk][gi])
                po[nm] = dict(online=on, refit=rf, grad_cos=float(F.cosine_similarity(go, gr, 0)), grad_norm_ratio=float(go.norm() / (gr.norm() + 1e-30)))
        dep = {}
        for nm, xk, yk in (("u1|r2", "u1", "r2"), ("u2|r1", "u2", "r1"), ("u1|r1", "u1", "r1"), ("u2|r2", "u2", "r2")):
            c = fit(Ftr[xk], Ftr[yk], a.steps, B, dev, 11)
            dep[nm] = crit_metrics(c, Fho[xk], Fho[yk], B, gen, dev)
        po["ssl_dependence"] = dep
        lk = {}
        for rep in ("u1", "u2", "r1", "r2", "h1", "h2"):
            Ztr, Zva, Zho = Ftr[rep].cpu().numpy(), Fva[rep].cpu().numpy(), Fho[rep].cpu().numpy()
            for f in FACT:
                lk[f"{rep}|{f}"] = 100 * probe(Ztr, lab["train"][f], Zva, lab["val"][f], {"held": (Zho, lab["held"][f])}, 0,
                                               n_cls=int(max(lab[s][f].max() for s in lab)) + 1)["held"]
        po["accessibility"] = lk
        po["erank"] = {k: erank(Fho[k]) for k in ("u1", "u2", "r1", "r2")}
        out["points"][pn] = dict(lam=list(lam), **po)
        print(f"  {a.run} {a.which} {pn}: " + (f"C12 online auc {po['C12']['online']['auc']:.3f} refit {po['C12']['refit']['auc']:.3f} cos {po['C12']['grad_cos']:+.2f} | " if "C12" in po else "")
              + f"dep u1|r2 auc {dep['u1|r2']['auc']:.3f} u1|r1 {dep['u1|r1']['auc']:.3f} | shape from u1 {lk['u1|R']:.1f} def {lk['u1|U1']:.1f} | tex from u2 {lk['u2|U2']:.1f}", flush=True)
    os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, f"mon42_{a.run}__{a.which}.json")
    json.dump(out, open(fp, "w")); print("->", fp)


if __name__ == "__main__":
    main()
