"""Experiment 42 stage C (sections 8-9) on ONE frozen Trifeature checkpoint: which semantic factors would each CLUB formulation
remove from the unique head u_k? Labels are used ONLY in diagnostic probes; nothing here trains the SSL model.

Formulations (the penalty acts on u_k; the reference is stop-gradient):
  C0  CLUB(u_k, sg r_k)        within-modal shared head (STEER V2.0)
  C1  CLUB(u_k, sg r_other)    cross-modal shared head
  C2  CLUB(u_k, sg h_other)    cross-modal encoder output
  C3  CLUB(u_k, sg u_other)    unique-to-unique, directional (one directed term per modality)
For each modality k, preference (R / U1 / U2 / C / mixed 0.5,0.25,0.25) and formulation:
  1 a fresh critic fitted on frozen TRAIN rows (within-preference, Adam 3e-4, --steps), CLUB estimate and held-out AUC
  2 g_club = d CLUB / d u_k on held-out rows; the descent direction is -g_club
  3 alignment of -g_club with: the gradient of the unique SSL objective -d NT-Xent(u_k, u_k') / d u_k (two augmented views), and the
    diagnostic supervised directions d log p(y_f | u_k) / d u_k of linear probes for shape (R), deformation (U1), texture (U2)
    (mean per-sample cosine; > 0 = CLUB descent INCREASES that factor's evidence, < 0 = suppresses it)
  4 perturbation check: u' = normalize(u - eps * g_club / ||g_club|| * ||u||) for eps in (0.05, 0.1, 0.2); accuracy of the FIXED probes
    on u' minus on u, per factor, and the CLUB estimate on u' (the gradient conclusion must reproduce as an accuracy change)
Plus dependence / leakage on u_k: linear and RBF CKA with r_k, r_other, h_other, u_other.
    python3 steer_v2/exp42_factorcl/semgrad42.py --run exp27_cond_d9600unifullexcl_s42 --which final --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"), os.path.join(HERE, "..", "exp40_fast_club"),
                os.path.join(HERE, "..", "exp11_adapter_placement")]
from common import load, trunk, head, mix, DATA                   # noqa: E402
from probe_encoders import Imgs                                    # noqa: E402
from lib.paths import PHASES                                       # noqa: E402
from pareto_ssl.factorcl import CLUBInfoNCECritic                  # noqa: E402
from pareto_ssl.losses import nt_xent                              # noqa: E402
import fast40 as F40                                               # noqa: E402

PTS = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3), "mixed": (0.5, 0.25, 0.25)}
FACT = ("R", "U1", "U2")


class AugImgs(torch.utils.data.Dataset):
    def __init__(self, recs, key, seed):
        from pareto_ssl.datasets import _remap, _aug_for, PAIR
        self.recs, self.key, self.remap, self.aug, self.seed = recs, key, _remap, _aug_for(PAIR[0] if key == "M1_path" else PAIR[1]), seed

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        torch.manual_seed(self.seed * 100003 + i)
        return self.aug(Image.open(self.remap(self.recs[i][self.key], DATA)).convert("RGB"))


@torch.no_grad()
def feats(m, X1, X2, lam, dev, bs=500):
    (a, b), (c, d) = mix(lam); o = {k: [] for k in ("h1", "h2", "r1", "r2", "u1", "u2")}
    for i in range(0, len(X1), bs):
        h1 = head(m["enc_m1"], trunk(m["enc_m1"], X1[i:i + bs].to(dev)), a, b); h2 = head(m["enc_m2"], trunk(m["enc_m2"], X2[i:i + bs].to(dev)), c, d)
        for k, v in (("h1", h1), ("h2", h2), ("r1", m["proj_r1"](h1)), ("r2", m["proj_r2"](h2)), ("u1", m["proj_u1"](h1)), ("u2", m["proj_u2"](h2))):
            o[k].append(v)
    return {k: torch.cat(v) for k, v in o.items()}


def fit_probe(Z, y, n_cls, dev, steps=300):
    W = torch.zeros(Z.shape[1], n_cls, device=dev, requires_grad=True); b = torch.zeros(n_cls, device=dev, requires_grad=True)
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    o = torch.optim.LBFGS([W, b], lr=1, max_iter=steps, line_search_fn="strong_wolfe")
    yt = torch.as_tensor(y, device=dev)

    def clo():
        o.zero_grad(); l = F.cross_entropy(((Z - mu) / sd) @ W + b, yt) + 1e-3 * (W ** 2).sum(); l.backward(); return l
    o.step(clo)
    return lambda z: ((z - mu) / sd) @ W + b


def lin_cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float((X.T @ Y).norm() ** 2 / ((X.T @ X).norm() * (Y.T @ Y).norm()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--which", default="final"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600); ap.add_argument("--n-train", type=int, default=2400); ap.add_argument("--n-held", type=int, default=1000)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true"); a = ap.parse_args(); dev = a.device; B = 128
    if a.small:
        a.steps, a.n_train, a.n_held = 20, 512, 512
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run)
    m, cfg = load(ck, a.which, dev)
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))[:a.n_held]
    tr = recs[:a.n_train]
    L = {s: {f: np.array([r[f] for r in rr]) for f in FACT} for s, rr in (("train", tr), ("held", held))}
    ld = lambda rr, k: torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, k), batch_size=250, num_workers=8)))        # noqa: E731
    la = lambda rr, k, s: torch.cat(list(torch.utils.data.DataLoader(AugImgs(rr, k, s), batch_size=250, num_workers=8)))     # noqa: E731
    Xtr, Xho = (ld(tr, "M1_path"), ld(tr, "M2_path")), (ld(held, "M1_path"), ld(held, "M2_path"))
    nv = min(512, a.n_held)
    Xa, Xb = (la(held[:nv], "M1_path", 1), la(held[:nv], "M2_path", 1)), (la(held[:nv], "M1_path", 2), la(held[:nv], "M2_path", 2))
    pts = PTS if cfg.get("arm") == "cond" else {"pinned": tuple(cfg.get("train_lam") or PTS["C"])}
    out = dict(run=a.run, which=a.which, points={})
    for pn, lam in pts.items():
        Ftr, Fho = feats(m, *Xtr, lam, dev), feats(m, *Xho, lam, dev)
        Fa, Fb = feats(m, *Xa, lam, dev), feats(m, *Xb, lam, dev)
        po = {}
        for k in (1, 2):
            o = 3 - k; u_tr, u_ho = Ftr[f"u{k}"], Fho[f"u{k}"]
            probes = {f: fit_probe(u_tr, L["train"][f], int(max(L["train"][f].max(), L["held"][f].max())) + 1, dev) for f in FACT}
            base_acc = {f: float((probes[f](u_ho).argmax(1).cpu().numpy() == L["held"][f]).mean()) for f in FACT}
            # supervised diagnostic directions d log p(y_f | u) / d u on held rows
            uh = u_ho.clone().requires_grad_()
            gsup = {}
            for f in FACT:
                lp = -F.cross_entropy(probes[f](uh), torch.as_tensor(L["held"][f], device=dev), reduction="sum")
                gsup[f], = torch.autograd.grad(lp, uh)
            # SSL unique-objective direction on two augmented views (first nv held rows)
            ua = Fa[f"u{k}"].clone().requires_grad_(); gssl, = torch.autograd.grad(-nt_xent(ua, Fb[f"u{k}"]), ua)
            res = dict(base_acc=base_acc, dependence={t: lin_cka(u_ho, Fho[t]) for t in (f"r{k}", f"r{o}", f"h{o}", f"u{o}")})
            for cn, tgt in (("C0", f"r{k}"), ("C1", f"r{o}"), ("C2", f"h{o}"), ("C3", f"u{o}")):
                y_tr, y_ho = Ftr[tgt], Fho[tgt]
                torch.manual_seed(7); c = CLUBInfoNCECritic(u_tr.shape[1], y_tr.shape[1], 512, 1, "relu").to(dev); oc = torch.optim.Adam(c.parameters(), lr=3e-4)
                g_ = torch.Generator().manual_seed(3)
                for _ in range(a.steps):
                    idx = torch.randint(0, len(u_tr), (B,), generator=g_).to(dev); oc.zero_grad(); F40.club_learning_loss(c, u_tr[idx], y_tr[idx], True).backward(); oc.step()
                # gradient of the CLUB estimate wrt u on held rows (blocks of B, as in training)
                g_club = torch.zeros_like(u_ho); est = []
                for s0 in range(0, len(u_ho) - B + 1, B):
                    x = u_ho[s0:s0 + B].clone().requires_grad_(); v = F40.club_estimate(c, x, y_ho[s0:s0 + B], True); est.append(float(v))
                    g_club[s0:s0 + B], = torch.autograd.grad(v, x)
                n = (len(u_ho) // B) * B
                cos = lambda A, Bm: float(F.cosine_similarity(A[:n], Bm[:n], dim=1).mean())          # noqa: E731
                al = {f"sup_{f}": cos(-g_club, gsup[f]) for f in FACT}
                al["ssl_U"] = float(F.cosine_similarity(-g_club[:nv], gssl, dim=1).mean())
                pert = {}
                for eps in (0.05, 0.1, 0.2):
                    d_ = g_club[:n] / (g_club[:n].norm(dim=1, keepdim=True) + 1e-12)
                    up = F.normalize(u_ho[:n] - eps * d_ * u_ho[:n].norm(dim=1, keepdim=True), dim=1)
                    with torch.no_grad():
                        pert[eps] = {f: float((probes[f](up).argmax(1).cpu().numpy() == L["held"][f][:n]).mean()) - float((probes[f](u_ho[:n]).argmax(1).cpu().numpy() == L["held"][f][:n]).mean()) for f in FACT}
                        pert[eps]["club_after"] = float(np.mean([float(F40.club_estimate(c, up[s0:s0 + B], y_ho[s0:s0 + B], True)) for s0 in range(0, n, B)]))
                res[cn] = dict(club_est=float(np.mean(est)), alignment=al, perturbation=pert)
            po[f"m{k}"] = res
            print(f"  {a.run} {pn} m{k}: " + " | ".join(f"{cn} R {po[f'm{k}'][cn]['alignment']['sup_R']:+.2f} U1 {po[f'm{k}'][cn]['alignment']['sup_U1']:+.2f} "
                                                      f"U2 {po[f'm{k}'][cn]['alignment']['sup_U2']:+.2f} ssl {po[f'm{k}'][cn]['alignment']['ssl_U']:+.2f}" for cn in ("C0", "C1", "C2", "C3")), flush=True)
        out["points"][pn] = dict(lam=list(lam), **po)
    os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, f"semgrad42_{a.run}__{a.which}.json")
    json.dump(out, open(fp, "w")); print("->", fp)


if __name__ == "__main__":
    main()
