"""Exp48: shared-conditioned SimCLR and joint dimensional reduction (2 x 2, seed 42). Plain AlexNet encoders, four heads; no preference, PaLoRA, CLUB,
HSIC objective, mining, noise or residual. Protocol: EXP48_protocol_*.md
arch   orig: encoder 512, heads 512 -> 512 -> 256;  red: encoder 256, heads 256 -> 256 -> 64 (V1 ProjectionHead: hidden = input width). Same conv initialisation.
stage  A (30 epochs): L = L_R + L_U1 + L_U2 with standard SimCLR; saves model, optimiser, scheduler, bandwidth buffer.
       B (170 epochs): --unique std (SimCLR) or cond (negatives weighted by the OTHER modality's detached r), both from the SAME stage-A checkpoint and batches;
       cond weights = (1 - rho) + rho * w, rho 0 -> 1 linearly over 10 epochs.
kernel w_ij ~ exp(-||r_i - r_j||^2 / 2 s^2) on L2-normalised r of the other modality (same image, same view index), normalised to sum = number of negatives.
       s: bisection so that the mean effective number of negatives (sum w)^2 / sum w^2 = ESS_FRAC x (2B - 2), on r of the last 8 TRAINING batches; redone every 6 steps.
Extension (EXP48EXT_protocol_*.md): arch red128 = encoder 256, heads 256 -> 256 -> 128; --unique condmine = cond + the Exp29 unified U1 objective (mined partner).
Recipe as Exp29: AdamW 3e-4 (wd 1e-4), cosine per epoch over 200, 2,400 of 9,600 pairs per epoch, batch 128, temperature 0.1.
    python3 steer_v2/exp48_conditional/train48.py --arch orig --stage A;   ... --arch orig --stage B --unique cond;   ... --verify
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"), os.path.join(HERE, "..", "exp40_fast_club")]
import train as T                                                  # noqa: E402
from common import build, DATA                                     # noqa: E402
from pareto_ssl.losses import infonce_cross, nt_xent               # noqa: E402
from pareto_ssl.datasets import N_TRAIN, PAIR, _aug_for, _remap                            # noqa: E402
from pareto_ssl.benchmark import set_seed                          # noqa: E402
from lib.paths import PHASES                                       # noqa: E402

ARCH = {"orig": (512, 256), "red": (256, 64), "red128": (256, 128)}; TAU, B, ESS_FRAC, EP_A, EP, RAMP, CAL = 0.1, 128, 0.5, 30, 200, 10, 6
NETS = ("enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2")


def neg_mask(n, dev):
    i = torch.arange(2 * n, device=dev); return (i[:, None] != i[None]) & (i[:, None] != (i[None] + n) % (2 * n))       # neither self nor the other view


def kernel(R, s):
    """R (2n, d) = [view a; view b] of the other modality. Returns w (2n, 2n): zero off the negatives, rows sum to 2n - 2."""
    R = F.normalize(R.detach(), dim=1); ng = neg_mask(len(R) // 2, R.device); d2 = (2 - 2 * R @ R.T).clamp(min=0)
    return (-d2 / (2 * s * s)).masked_fill(~ng, float("-inf")).softmax(1) * (len(R) - 2)


def ess(w):
    return w.sum(1) ** 2 / (w ** 2).sum(1)


def calibrate(buf, frac=ESS_FRAC):
    lo, hi = 1e-3, 1e2                                              # ESS increases with s
    for _ in range(25):
        s = math.sqrt(lo * hi); e = float(torch.stack([ess(kernel(R, s)).mean() / (len(R) - 2) for R in buf]).mean()); lo, hi = (s, hi) if e < frac else (lo, s)
    return math.sqrt(lo * hi)


def cond_simclr(za, zb, w=None):
    """symmetric SimCLR with weighted negatives; w = None or all ones on the negatives = NT-Xent."""
    n = len(za); Z = torch.cat([za, zb]); S = Z @ Z.T / TAU; ng = neg_mask(n, Z.device)
    if w is not None:
        S = S + torch.where(ng, w.clamp(min=1e-12).log(), torch.zeros_like(S))
    S = S.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=Z.device), float("-inf"))
    return F.cross_entropy(S, (torch.arange(2 * n, device=Z.device) + n) % (2 * n))


class MinedViews(T.ExpandedTrain):
    """the usual views, plus record id, partner id and one augmented view of the partner PAIR (M1 for u1, M2 for its shared weight).
    Partner augmentations use their own random stream, so the usual views are identical to those of the runs without mining."""
    def __init__(self, data, extra, partners):
        super().__init__(data, extra); self.p = partners.astype(int); assert len(self.p) == len(self.records) and (self.p >= 0).all()

    def __getitem__(self, i):
        v = super().__getitem__(i); st, py = torch.get_rng_state(), random.getstate(); sd = int(torch.randint(2 ** 40, (1,))); torch.manual_seed(sd + 7919); random.seed(sd)
        q = self.records[int(self.p[i])]; x = [_aug_for(md)(Image.open(_remap(q[k], self.data_dir)).convert("RGB")) for md, k in zip(PAIR, ("M1_path", "M2_path"))]
        torch.set_rng_state(st); random.setstate(py); return v[0], v[1], i, int(self.p[i]), x[0], x[1]


def cond_unified(za, zb, zp, Ri, Rp, bi, pi, s, rho, alpha):
    """Exp26/29 unified U1 objective with shared-conditioned negatives. Candidates [za; zb; zp]; positives: other view (weight 1), own mined partner (weight alpha);
    images identical to the anchor or to its partner are never negatives. w ~ exp(-||r_i - r_j||^2 / 2 s^2), r of the candidates' OWN M2 image, sum = number of negatives."""
    n = len(za); dev = za.device; A = torch.cat([za, zb]); S = A @ torch.cat([A, zp]).T / TAU; r = torch.arange(2 * n, device=dev); im = r % n; inst, mined = (r + n) % (2 * n), 2 * n + im
    col = torch.cat([bi, bi, pi]); ng = (col[None] != bi[im][:, None]) & (col[None] != pi[im][:, None])
    Ri, Rp = F.normalize(Ri.detach(), dim=1), F.normalize(Rp.detach(), dim=1); d2 = (2 - 2 * Ri @ torch.cat([Ri, Rp]).T).clamp(min=0); cnt = ng.sum(1, keepdim=True)
    w = (-d2 / (2 * s * s)).masked_fill(~ng, float("-inf")).softmax(1) * cnt; mix = (1 - rho) + rho * w; keep = ng.clone(); keep[r, inst] = True; keep[r, mined] = True
    lp = (S + torch.where(ng, mix.clamp(min=1e-12).log(), torch.zeros_like(S))).masked_fill(~keep, float("-inf")).log_softmax(1); ti, tm = -lp[r, inst].mean(), -lp[r, mined].mean()
    return ti + alpha * tm, dict(inst=ti, mined=tm, w=w, ng=ng, sim_mined=S[r, mined].mean() * TAU, shared_sim_partner=1 - d2[r, mined].mean() / 2, ess_frac=(ess(w) / cnt[:, 0]).mean(), n_neg=cnt.float().mean())


def make(arch, seed, dev):
    e, p = ARCH[arch]; set_seed(seed); ref = build("off", dev, 512, 256, seed=seed)
    if arch == "orig":
        return ref
    set_seed(seed); m = build("off", dev, e, p, seed=seed)
    for k in ("enc_m1", "enc_m2"):                                 # identical convolutional initialisation in both architectures
        m[k].features.load_state_dict(ref[k].features.state_dict())
    if arch == "red128":                                           # matched to red (Exp48 D): same encoders and same first head layer; only the last layer differs in size
        set_seed(seed); d = build("off", dev, *ARCH["red"], seed=seed)
        for k in NETS[:2]:
            m[k].classifier.load_state_dict(d[k].classifier.state_dict())
        for k in NETS[2:]:
            m[k].net[0].load_state_dict(d[k].net[0].state_dict())
    return m


def forward(m, x):
    h = [m["enc_m1"](x[0]), m["enc_m1"](x[1]), m["enc_m2"](x[2]), m["enc_m2"](x[3])]
    return dict(h1=h[0], h2=h[2], r1=m["proj_r1"](h[0]), r2=m["proj_r2"](h[2]), u1a=m["proj_u1"](h[0]), u1b=m["proj_u1"](h[1]), u2a=m["proj_u2"](h[2]), u2b=m["proj_u2"](h[3]),
                R1=torch.cat([m["proj_r1"](h[0]), m["proj_r1"](h[1])]).detach(), R2=torch.cat([m["proj_r2"](h[2]), m["proj_r2"](h[3])]).detach())


def objectives(o, s, rho, mine=None):
    """L_R, L_U1 (weights from r2), L_U2 (weights from r1); rho = 0 is standard SimCLR."""
    W = {1: kernel(o["R2"], s[0]), 2: kernel(o["R1"], s[1])}
    mix = {k: (1 - rho) + rho * w for k, w in W.items()}
    u1 = cond_simclr(o["u1a"], o["u1b"], mix[1] if rho else None) if mine is None else mine["fn"](o, s[0], rho)
    return {"R": infonce_cross(o["r1"], o["r2"]), "U1": u1, "U2": cond_simclr(o["u2a"], o["u2b"], mix[2] if rho else None)}, W


def verify():
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); n = 128
    za, zb = (F.normalize(torch.randn(n, 256, device=dev, dtype=torch.float64), dim=1) for _ in range(2)); ng = neg_mask(n, dev)
    ref = nt_xent(za, zb); one = cond_simclr(za, zb, ng.double()); print("w = 1 vs NT-Xent:", abs(float(ref - one)), "| w = None:", abs(float(ref - cond_simclr(za, zb))))
    R = torch.randn(2 * n, 64, device=dev, dtype=torch.float64); w = kernel(R, 0.5); print("row sums = 254:", float((w.sum(1) - 254).abs().max()), "| weight on self / positive:", float(w[~ng].abs().max()))
    i, S = 3, torch.cat([za, zb]) @ torch.cat([za, zb]).T / TAU; den = S[i, i + n].exp() + sum(w[i, j] * S[i, j].exp() for j in range(2 * n) if j not in (i, i + n))
    A = cond_simclr(za, zb, w); manual = torch.stack([-(S[k, (k + n) % (2 * n)] - (S[k, (k + n) % (2 * n)].exp() + (w[k] * S[k].exp())[ng[k]].sum()).log()) for k in range(2 * n)])
    print("formula, all anchors:", abs(float(A - manual.mean())), "| anchor 3 by explicit loop:", abs(float(-(S[i, i + n] - den.log()) - manual[i])))
    s = calibrate([R]); print("calibrated ESS fraction:", float(ess(kernel(R, s)).mean() / 254)); ok = abs(float(ref - one)) < 1e-10 and abs(float(A - manual.mean())) < 1e-10 and float(w[~ng].abs().max()) == 0
    bi = torch.arange(n, device=dev); pi = torch.randint(0, 400, (n,), device=dev); pi = torch.where(pi == bi, pi + 400, pi); pi[5] = pi[6]; zp = F.normalize(torch.randn(n, 256, device=dev, dtype=torch.float64), dim=1)
    u0 = T.unified_u1(za, zb, zp, torch.ones(n, dtype=torch.bool, device=dev), bi, pi, "unified", 0.7); u, q = cond_unified(za, zb, zp, R, R[:n] + 0.1, bi, pi, 0.5, 0.0, 0.7); d0 = abs(float(u0 - u))
    u, q = cond_unified(za, zb, zp, R, R[:n] + 0.1, bi, pi, 0.5, 1.0, 0.7); Zc = torch.cat([za, zb, zp]); lo = 0.0; col = torch.cat([bi, bi, pi]); Rc = F.normalize(torch.cat([R, R[:n] + 0.1]), dim=1)
    for k in range(2 * n):                                         # the whole conditional objective, written out independently
        nb = [j for j in range(3 * n) if col[j] != bi[k % n] and col[j] != pi[k % n]]; kw = torch.exp(-((Rc[k] - Rc[nb]) ** 2).sum(1) / 0.5); kw = kw / kw.sum() * len(nb)
        e = (Zc @ Zc[k] / TAU).exp(); den = e[(k + n) % (2 * n)] + e[2 * n + k % n] + (kw * e[nb]).sum(); lo = lo - ((e[(k + n) % (2 * n)] / den).log() + 0.7 * (e[2 * n + k % n] / den).log()) / (2 * n)
    r_ = torch.arange(2 * n, device=dev); wp = float(q["w"][r_, (r_ + n) % (2 * n)].abs().max() + q["w"][r_, 2 * n + r_ % n].abs().max() + q["w"][r_, r_].abs().max()); d1 = abs(float(lo - u))
    print("mined objective: rho = 0 vs Exp29 unified_u1", d0, "| explicit loop at rho = 1", d1, "| weight on self / both positives", wp); ok &= max(d0, d1) < 1e-10 and wp == 0
    a_, b_ = make("red", 42, dev), make("red128", 42, dev); same = all(torch.equal(p, q_) for k in NETS[:2] for p, q_ in zip(a_[k].parameters(), b_[k].parameters())) and all(torch.equal(a_[k].net[0].weight, b_[k].net[0].weight) for k in NETS[2:])
    print("red128 starts from the encoders and first head layers of red:", same); ok &= same
    x = [torch.randn(16, 3, 224, 224, device=dev) for _ in range(6)]; o = forward(b_, x[:4]); u, _ = cond_unified(o["u1a"], o["u1b"], b_["proj_u1"](b_["enc_m1"](x[4])), o["R2"], b_["proj_r2"](b_["enc_m2"](x[5])), torch.arange(16, device=dev), torch.arange(16, device=dev) + 50, 0.5, 1.0, 1.0)
    got = {k for k in NETS if any(g is not None and float(g.abs().sum()) > 0 for g in torch.autograd.grad(u, list(b_[k].parameters()), retain_graph=True, allow_unused=True))}; ok &= got == {"enc_m1", "proj_u1"}; print("mined L_U1 updates", sorted(got))
    for arch in ARCH:
        m = make(arch, 42, dev); x = [torch.randn(16, 3, 224, 224, device=dev) for _ in range(4)]; L, _ = objectives(forward(m, x), (0.5, 0.5), 1.0)
        want = {"R": {"enc_m1", "enc_m2", "proj_r1", "proj_r2"}, "U1": {"enc_m1", "proj_u1"}, "U2": {"enc_m2", "proj_u2"}}
        for o in L:
            got = {k for k in NETS if any(g is not None and float(g.abs().sum()) > 0 for g in torch.autograd.grad(L[o], list(m[k].parameters()), retain_graph=True, allow_unused=True))}
            ok &= got == want[o]; print(arch, f"L_{o} (rho = 1) updates", sorted(got), "OK" if got == want[o] else "WRONG")
        cnt = {k: sum(p.numel() for p in m[k].parameters()) for k in NETS}; print(arch, "encoder", tuple(m["enc_m1"].classifier.weight.shape), "head", [tuple(l.weight.shape) for l in m["proj_r1"].net if hasattr(l, "weight")], cnt, "total", sum(cnt.values()),
                                                                                  "| conv", sum(p.numel() for p in m["enc_m1"].features.parameters()))
    print("VERIFY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arch", choices=list(ARCH)); ap.add_argument("--stage", choices=["A", "B"]); ap.add_argument("--unique", choices=["std", "cond", "condmine"], default="std")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--workers", type=int, default=11); ap.add_argument("--verify", action="store_true"); ap.add_argument("--tag", default="")
    ap.add_argument("--max-epochs", type=int, default=0, help="TEST ONLY: epochs run in this stage"); ap.add_argument("--no-gate", action="store_true", help="TEST ONLY"); a = ap.parse_args()
    if a.verify:
        verify()
    from torch.utils.tensorboard import SummaryWriter
    from evalfast import lin_cka, hsic_rbf
    from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); root = PHASES["exp29"].parent; pre = f"exp48{a.tag}_{a.arch}"
    name = f"{pre}_stageA_s{a.seed}" if a.stage == "A" else f"{pre}_{a.unique}_s{a.seed}"; ck, ckA = root / "checkpoints" / name, root / "checkpoints" / f"{pre}_stageA_s{a.seed}"
    if (ck / "DONE").exists():
        print("already trained", name); return
    ck.mkdir(parents=True, exist_ok=True); m = make(a.arch, a.seed, dev); params = [p for k in NETS for p in m[k].parameters()]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP); ep0, buf = 0, ([], [])
    if a.stage == "B":
        st = torch.load(ckA / "stageA_state.pt", map_location=dev, weights_only=False); ep0 = st["epoch"]; opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"]); buf = tuple(list(b) for b in st["buf"])
        for k in NETS:
            m[k].load_state_dict(torch.load(ckA / f"{k}.pth", map_location=dev, weights_only=True))
    ep1 = (EP_A if a.stage == "A" else EP) if not a.max_epochs else ep0 + a.max_epochs
    XTRA = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"); MINE = a.stage == "B" and a.unique == "condmine"
    ds = MinedViews(DATA, XTRA, np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]) if MINE else T.ExpandedTrain(DATA, XTRA); assert len(ds) == 9600; off = 0 if a.stage == "A" else 1000
    dl = DataLoader(ds, batch_size=B, sampler=RandomSampler(ds, num_samples=2400, generator=torch.Generator().manual_seed(a.seed + off)), num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=True, generator=torch.Generator().manual_seed(a.seed + off + 1))
    val = json.load(open(os.path.join(DATA, "metadata.json")))[N_TRAIN:N_TRAIN + 200]; Xv = [torch.cat(list(DataLoader(Imgs(DATA, val, k), batch_size=200))).to(dev) for k in ("M1_path", "M2_path")]
    tb = SummaryWriter(str(root / "exp48_conditional" / "tb" / name)); step = ep0 * len(dl); hist = []
    tb.add_text("stage", f"Stage {a.stage} starts at step {step} (epoch {ep0 + 1})" + (f"; unique objective {a.unique}; conditional weights ramp to 1 by step {step + RAMP * len(dl)}" if a.stage == "B" else ""), step)

    @torch.no_grad()
    def diag(step):
        Z = dict(zip(("h1", "h2"), (m["enc_m1"](Xv[0]), m["enc_m2"](Xv[1])))); Z |= {f"{q}{k}": m[f"proj_{q}{k}"](Z[f"h{k}"]) for q in "ru" for k in (1, 2)}; N = {k: z.cpu().numpy() for k, z in Z.items()}
        for k, z in Z.items():
            s = torch.linalg.svdvals(z - z.mean(0)); p = s / s.sum(); er = float(torch.exp(-(p * torch.log(p + 1e-12)).sum())); v = z.var(0)
            for n, x in (("erank", er), ("erank_over_dim", er / z.shape[1]), ("var_mean", v.mean()), ("var_min", v.min()), ("norm", z.norm(dim=1).mean()), ("collapse_mean_cos", F.normalize(z.mean(0), dim=0) @ F.normalize(z, dim=1).mean(0))):
                tb.add_scalar(f"rep_{n}/{k}", float(x), step)
            tb.add_histogram(f"rep_dim_variance/{k}", v, step)
        for x, y in (("u1", "r1"), ("u1", "r2"), ("u2", "r2"), ("u2", "r1"), ("r1", "r2"), ("u1", "u2")):
            tb.add_scalar(f"monitor_cka/{x}_{y}", lin_cka(N[x], N[y]), step); tb.add_scalar(f"monitor_hsic_over_null/{x}_{y}", hsic_rbf(N[x], N[y], perms=5)["ratio"], step)
        S = Z["r1"] @ Z["r2"].T; rk = (S > S.diagonal()[:, None]).sum(1); L = float(infonce_cross(Z["r1"], Z["r2"])); q = dict(val_L_R=L, mi_bound_nats=math.log(200) - L, R1=float((rk < 1).float().mean()), R10=float((rk < 10).float().mean()))
        for k, v in q.items():
            tb.add_scalar(f"cross_modal_val/{k}", v, step)
        return q

    if a.stage == "B":
        diag(step)
    for ep in range(ep0, ep1):
        rho0 = ep - ep0 if a.stage == "B" and a.unique != "std" else None; s = (calibrate(buf[1]), calibrate(buf[0])) if len(buf[0]) >= 8 else None
        for it, (v1, v2, *mx) in enumerate(dl):
            x = [v.to(dev, non_blocking=True) for v in (*v1, *v2)]; o = forward(m, x); rho = 0.0 if rho0 is None else min(1.0, max(0.0, (rho0 + it / len(dl)) / RAMP)); assert s or not rho
            for b_, R in zip(buf, (o["R1"], o["R2"])):
                b_.append(R); del b_[:-8]
            if s and step % CAL == 0:                                # r moves during an epoch: follow it
                s = (calibrate(buf[1]), calibrate(buf[0])); tb.add_scalar("weights/bandwidth_U1_from_r2", s[0], step); tb.add_scalar("weights/bandwidth_U2_from_r1", s[1], step)
            mine, mq = None, {}
            if MINE:                                                 # partner weight ramps with rho, as the 10-epoch ramp of Exp29
                bi, pi, xp1, xp2 = (t.to(dev, non_blocking=True) for t in mx); zp = m["proj_u1"](m["enc_m1"](xp1))
                with torch.no_grad():
                    Rp = m["proj_r2"](m["enc_m2"](xp2))
                mine = dict(fn=lambda o, s1, rh: (lambda u: (mq.update(u[1]), u[0])[1])(cond_unified(o["u1a"], o["u1b"], zp, o["R2"], Rp, bi, pi, s1, rh, rh)))
            L, W = objectives(o, s or (1.0, 1.0), rho, mine); loss = L["R"] + L["U1"] + L["U2"]; opt.zero_grad(set_to_none=True)
            if step % 100 == 0:                                      # read-only
                G = {q: torch.autograd.grad(L[q], params, retain_graph=True, allow_unused=True) for q in L}; ix, i0 = {}, 0
                for k in NETS:
                    n_ = len(list(m[k].parameters())); ix[k] = range(i0, i0 + n_); i0 += n_
                fl = lambda q, k: torch.cat([(G[q][i] if G[q][i] is not None else torch.zeros_like(params[i])).flatten() for i in ix[k]])      # noqa: E731
                for q in L:
                    for k in NETS:
                        tb.add_scalar(f"grad_L_{q}/{k}", float(fl(q, k).norm()), step)
                for k in (1, 2):
                    tb.add_scalar(f"grad_cos/R_vs_U{k}_enc{k}", float(F.cosine_similarity(fl("R", f"enc_m{k}"), fl(f"U{k}", f"enc_m{k}"), 0)), step)
                leak = sum(float(fl(q, k).norm()) for q, ks in (("U1", ("enc_m2", "proj_r1", "proj_r2", "proj_u2")), ("U2", ("enc_m1", "proj_r1", "proj_r2", "proj_u1")), ("R", ("proj_u1", "proj_u2"))) for k in ks)
                tb.add_scalar("grad_check/leak_through_detached_or_foreign_paths", leak, step); assert leak == 0, "gradient routing violated"
            loss.backward(); lv = {k: float(v) for k, v in L.items()} if step % 10 == 0 else None
            if lv is not None:
                if not math.isfinite(float(loss)):
                    raise RuntimeError(f"non-finite loss at step {step}: {lv}")
                info = {f"loss/L_{k}": v for k, v in lv.items()} | {"loss/total": float(loss), "train/stage_B": float(a.stage == "B"), "weights/ramp_rho": rho, "train/lr": opt.param_groups[0]["lr"], "time/s_per_step": (time.time() - t0) / max(1, step - ep0 * len(dl))}
                for k in NETS:
                    info[f"grad_total/{k}"] = float(torch.sqrt(sum((p.grad ** 2).sum() for p in m[k].parameters() if p.grad is not None)))
                with torch.no_grad():
                    S = o["r1"] @ o["r2"].T; info["sim/R_pos"], info["sim/R_neg"] = float(S.diagonal().mean()), float((S.sum() - S.diagonal().sum()) / (B * (B - 1))); info["cross_modal_train/R@1"] = float((S.argmax(1) == torch.arange(B, device=dev)).float().mean())
                    for u, w in ((1, W[1]), (2, W[2])):
                        za, zb = o[f"u{u}a"], o[f"u{u}b"]; Z = torch.cat([za, zb]); Su = Z @ Z.T; ng = neg_mask(B, dev); info[f"sim/U{u}_pos"], info[f"sim/U{u}_neg_uniform"] = float((za * zb).sum(1).mean()), float(Su[ng].mean())
                        if s:                                       # weights are monitored in every arm; they act on the loss only when rho > 0
                            p = w / w.sum(1, keepdim=True); e = ess(w); Ro = o["R2"] if u == 1 else o["R1"]; Sr = Ro @ Ro.T
                            info |= {f"sim/U{u}_neg_weighted": float((p * Su).sum(1).mean()), f"weights/U{u}_shared_sim_weighted_neg": float((p * Sr).sum(1).mean()), f"weights/U{u}_shared_sim_uniform_neg": float(Sr[ng].mean()),
                                     f"weights/U{u}_ess_mean": float(e.mean()), f"weights/U{u}_ess_min": float(e.min()), f"weights/U{u}_entropy_nats": float(-(p * (p + 1e-12).log()).sum(1).mean()), f"weights/U{u}_max": float(w.max()),
                                     f"loss/U{u}_standard": float(cond_simclr(za, zb)), f"loss/U{u}_fully_weighted": float(cond_simclr(za, zb, w))}
                            if step % 200 == 0:
                                tb.add_histogram(f"weights/U{u}_distribution", w[ng], step)
                    if MINE:
                        info |= {"mining/loss_instance": float(mq["inst"]), "mining/loss_partner": float(mq["mined"]), "mining/partner_weight": rho, "mining/sim_u1_partner": float(mq["sim_mined"]), "mining/shared_sim_anchor_partner": float(mq["shared_sim_partner"]),
                                 "mining/ess_fraction": float(mq["ess_frac"]), "mining/negatives_per_anchor": float(mq["n_neg"]), "mining/weight_share_partner_columns": float(mq["w"][:, 2 * B:].sum() / mq["w"].sum()), "mining/partner_already_in_batch": float(torch.isin(pi, bi).float().mean())}
                        if step % 200 == 0:
                            tb.add_histogram("mining/U1_weight_distribution", mq["w"][mq["ng"]], step)
                for k, v in info.items():
                    tb.add_scalar(k, v, step)
                hist.append(dict(step=step, rho=rho, **{k: round(v, 5) for k, v in lv.items()}))
            opt.step(); step += 1
        sch.step()
        if (ep + 1) % 5 == 0 or ep + 1 == ep1:
            q = diag(step); print(f"ep {ep + 1} step {step} rho {rho:.2f} bandwidth {s} {hist[-1]} {({k: round(v, 3) for k, v in q.items()})} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    e, p = ARCH[a.arch]; cfg = dict(name=name, arm="off", arch=a.arch, stage=a.stage, unique=a.unique, seed=a.seed, latent_dim=e, proj_dim=p, head_hidden=None, placement="final", encoder="lora_alexnet", lam="C", loss_weight="sum", sigma=0.0,
                                    active=["R", "U1", "U2"], epochs=[ep0, ep1], ess_frac=ESS_FRAC, ramp_epochs=RAMP, bandwidth=s, cross_modal_val=q, minutes=(time.time() - t0) / 60, command=" ".join(sys.argv))
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"{k}.pth")
    if a.stage == "A":
        torch.save(dict(epoch=ep1, opt=opt.state_dict(), sch=sch.state_dict(), buf=buf), ck / "stageA_state.pt")
    json.dump(cfg, open(ck / "config.json", "w"), indent=1); json.dump(hist, open(ck / "train_log.json", "w")); tb.close()
    if a.stage == "A" and q["mi_bound_nats"] < 1.0 and not a.no_gate:   # label-free gate: r1, r2 must share >= 1 nat on validation pairs
        print(f"GATE FAILED: shared representations not informative after stage A ({q}); stage B not started"); sys.exit(4)
    (ck / "DONE").touch(); print("DONE", name, f"{cfg['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
