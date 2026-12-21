"""Experiment 36, Phase A (sections 4-7) and Phase B (sections 9-10): CLUB critics on FROZEN checkpoints.

Encoders, adapters and heads are frozen (eval mode, no optimiser on them). Critics, with STEER's class, loss and
optimiser (Adam, the training lr, the training gradient clip: MultiBench 1.0, Trifeature none), are compared on IDENTICAL
inputs, splits, batch construction and loss:
  A  original trained critic          (stored in Trifeature checkpoints and in Exp36 runs; NOT in Exp31/Exp35 MultiBench runs
                                        -> reported as missing, never substituted)
  B  A + k further updates             C  fresh critic (random init) + k updates
Every update uses a NEW training batch (rotating through the training loader); representations are pooled over the
preference set exactly as in training (15 grid preferences -> N = 15 x 128 = 1920) or taken at one preference (N = 128).
Validation: a fixed set of held-out representations (MultiBench: validation views; Trifeature: 1024 held-out images),
scored in chunks of 128: InfoNCE critic loss (the critic's conditional-likelihood objective), CLUB estimate, paired vs
shuffled AUC; generalisation gap = validation loss - training loss.
  convergence (section 6)  k in 0, 1, 3, 5, 10, 25, 50, 100, 300, 1000 (pooled: A, B, C; per preference: A, B to 100, C to 300)
  preference tracking (9)  the pooled critic C evaluated at each single preference vs a critic fitted at that preference
  learning rate (10)       C pooled, 300 updates at 0.1x, 1x, 3x, 10x the training lr
  gradients (section 7)    on 2 fixed training batches, at R / U1 / U2 / centroid / mixed: the CLUB gradient
                           (lam_Uk * max(0, CLUB(u_k, r_k.detach()))) routed to its group, from A, B(100), C after 1 / 10 / 100
                           updates and C converged (1000); per layer group: norm, RMS, ratio to the routed SSL gradient of
                           the same objective, cos with C-converged and with A, cos with the SSL gradient, non-zero tensor share
    python3 steer_v2/exp36_critic_annealing/critic36.py --source real --dataset mosei_multitask --model V2_exclusive --seed 42 --out <dir>
    python3 steer_v2/exp36_critic_annealing/critic36.py --source trifeature --run exp27_cond_d9600unifullexcl_s42 --out <dir>
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp31_real_world"), os.path.join(HERE, "..", "exp33_real_world_audit"),
                os.path.join(HERE, "..", "exp34_real_specialists"), os.path.join(HERE, "..", "exp28_steer_v2_reference"),
                os.path.join(HERE, "..", "exp32_adapter_strength_and_interference")]
import train_mb_v2 as TR                                            # noqa: E402  (critic_backward, fwd, groups, loaders)

GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
PTS = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3),
       "R-heavy": (0.5, 0.25, 0.25), "U1-heavy": (0.25, 0.5, 0.25), "U2-heavy": (0.25, 0.25, 0.5)}
KS = (0, 1, 3, 5, 10, 25, 50, 100, 300, 1000)


# ------------------------------------------------------------------ data / model providers
class Real:
    def __init__(self, a):
        import common33 as C
        from gradients34 import load_v2, param_groups
        reg = C.registry(a.dataset); self.d = reg[a.model][0].format(seed=a.seed)
        self.models = load_v2(self.d, a.dataset, a.device)
        self.ev, self.et, self.heads, cv, ct = self.models
        self.crit = {"v": cv, "t": ct}
        self.original = {}
        for k, f in (("v", "club_v.pth"), ("t", "club_t.pth")):
            p = os.path.join(self.d, f)
            if os.path.exists(p):
                self.crit[k].load_state_dict(torch.load(p, map_location=a.device)); self.original[k] = copy.deepcopy(self.crit[k])
        self.meta = json.load(open(os.path.join(self.d, "train_meta.json")))
        self.beta, self.lr, self.clip, self.dev = float(self.meta["lam_club"]), 3e-4, 1.0, a.device
        self.loader = TR.MB._ssl_loader(a.dataset, 128, num_workers=2); self.it = iter(self.loader)
        self.val = [tuple(x.float().to(a.device) for x in (b1[0], b1[1], b2[0], b2[1])) for i, (b1, b2) in zip(range(8), TR.ssl_val_loader(a.dataset, 128))]
        self.G = param_groups(self.ev, self.et, self.heads); RG = TR.groups(self.ev, self.et, self.heads)
        self.allowed = {(m, g): all(any(p is q for q in RG["U1" if m == "v" else "U2"]) for p in ps) for m in ("v", "t") for g, ps in self.G.items()}
        for x in (self.ev, self.et, *self.heads.values()):
            x.eval()
        self.tag = f"{a.dataset}__{a.model}__s{a.seed}"

    def batch(self):
        try:
            b1, b2 = next(self.it)
        except StopIteration:
            self.it = iter(self.loader); b1, b2 = next(self.it)
        return tuple(x.float().to(self.dev) for x in (b1[0], b1[1], b2[0], b2[1]))

    def ur(self, b, lam, mod):
        k = 1 if mod == "v" else 2
        h = TR.fwd(self.ev if mod == "v" else self.et, b[0 if mod == "v" else 1], lam[0], lam[k])
        hu, hr = ("v_u", "v_r") if mod == "v" else ("t_u", "t_r")
        return self.heads[hu](h), self.heads[hr](h)

    def ssl(self, b, lam, mod):
        k = 1 if mod == "v" else 2
        e = self.ev if mod == "v" else self.et
        h, hb = TR.fwd(e, b[0 if mod == "v" else 1], lam[0], lam[k]), TR.fwd(e, b[2 if mod == "v" else 3], lam[0], lam[k])
        hu = "v_u" if mod == "v" else "t_u"
        return lam[k] * TR.MB.nt_xent(self.heads[hu](h), self.heads[hu](hb), temperature=0.1)


class Trif:
    def __init__(self, a):
        import preference_gradients as PG
        import simplex_diagnostics as SD
        from torch.utils.data import DataLoader
        self.PG, self.SD = PG, SD
        T, Cm = PG.T, PG.C
        ck = os.path.join(str(PG.PHASES["exp29"].parent / "checkpoints"), a.run); self.d = ck
        self.m, self.cfg = Cm.load(ck, getattr(a, "which", "cwes"), a.device)          # Exp40: --which final / epNNN (default cwes as before)
        self.crit = {"v": self.m["club_1"], "t": self.m["club_2"]}
        self.original = {"v": copy.deepcopy(self.m["club_1"]), "t": copy.deepcopy(self.m["club_2"])} if self.cfg.get("lam_club", 0.5) else {}
        self.beta, self.lr, self.clip, self.dev = float(self.cfg.get("lam_club", 0.5)), float(self.cfg.get("lr", 3e-4)), None, a.device
        XD = str(PG.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
        mp = np.load(os.path.join(PG.HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{self.cfg['seed']}.npz"))["full"]
        self.ds = T.MinedExpanded(Cm.DATA, XD, mp)
        T.U1_MODE, T.NN_ALPHA, T.U1_FORM = "mined_full", float(self.cfg.get("nn_weight", 1.0)), self.cfg.get("u1_form")
        self.loader = DataLoader(self.ds, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=8, drop_last=True)
        self.it = iter(self.loader)
        held = json.load(open(os.path.join(SD.DATA, "metadata_heldout.json")))[:1024]
        x = [torch.cat(list(DataLoader(SD.Imgs(SD.DATA, held, key), batch_size=256, num_workers=8))) for key in ("M1_path", "M2_path")]
        self.val = [(x[0][i:i + 128].to(a.device), x[1][i:i + 128].to(a.device), None, None) for i in range(0, 1024, 128)]
        layers = list(PG.LAYER_IDX); self.G = {}
        for e, tag in (("enc_m1", "M1"), ("enc_m2", "M2")):
            for l in layers:
                self.G[f"{tag}:{l}:W"] = PG.base_params(self.m[e], l)
                self.G[f"{tag}:{l}:Radapter"] = PG.layer_params(self.m[e], l, ("A_r", "B_r")); self.G[f"{tag}:{l}:Uadapter"] = PG.layer_params(self.m[e], l, ("A_u", "B_u"))
        for h in ("proj_r1", "proj_r2", "proj_u1", "proj_u2"):
            self.G[h] = list(self.m[h].parameters())
        self.allowed = {(md, g): ((g.split(":")[0] == ("M1" if md == "v" else "M2") and "Radapter" not in g) or g == ("proj_u1" if md == "v" else "proj_u2"))
                        for md in ("v", "t") for g in self.G}
        for v in self.m.values():
            v.eval()
        self.tag = f"trifeature__{a.run}" + ("" if getattr(a, "which", "cwes") == "cwes" else f"__{a.which}")
        self.mined = None

    def batch(self):
        try:
            views, bidx, xp, pidx = next(self.it)
        except StopIteration:
            self.it = iter(self.loader); views, bidx, xp, pidx = next(self.it)
        self.mined = (views, bidx, xp, pidx)
        return (views[0][0].to(self.dev), views[1][0].to(self.dev), views[0], views[1])

    def ur(self, b, lam, mod):
        Cm = self.PG.C
        (a1, b1), (c1, d1) = Cm.mix(lam)
        if mod == "v":
            h = Cm.head(self.m["enc_m1"], Cm.trunk(self.m["enc_m1"], b[0]), a1, b1); return self.m["proj_u1"](h), self.m["proj_r1"](h)
        h = Cm.head(self.m["enc_m2"], Cm.trunk(self.m["enc_m2"], b[1]), c1, d1); return self.m["proj_u2"](h), self.m["proj_r2"](h)

    def ssl(self, b, lam, mod):
        T, Cm = self.PG.T, self.PG.C
        views, bidx, xp, pidx = self.mined
        T.U1_SHAPE_SIM = torch.zeros(1, device=self.dev); T.MINED_P = (xp.to(self.dev), (pidx >= 0).to(self.dev)); T.MINED_IDX = (bidx, pidx, None)
        tt = self.PG.terms(self.m, views, Cm.mix(lam), self.dev, club=False)
        T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
        k = 1 if mod == "v" else 2
        return lam[k] * tt[k]


# ------------------------------------------------------------------ critic training and evaluation
def pooled(P, b, lams, mod):
    with torch.no_grad():
        U, R = zip(*[P.ur(b, l, mod) for l in lams])
    return torch.cat(U), torch.cat(R)


@torch.no_grad()
def evaluate(P, cr, lams, mod):
    ll, est, pos, neg = [], [], [], []
    for b in P.val:
        for l in lams:
            u, r = P.ur(b, l, mod)
            ll.append(float(cr.learning_loss(u, r))); est.append(float(cr(u, r)))
            p = torch.randperm(len(u), generator=torch.Generator().manual_seed(0)).to(u.device)
            pos.append(cr._f(torch.cat([r, u], -1)).squeeze(-1).cpu()); neg.append(cr._f(torch.cat([r, u[p]], -1)).squeeze(-1).cpu())
    pos, neg = torch.cat(pos).numpy(), torch.cat(neg).numpy()
    return dict(val_infonce=float(np.mean(ll)), val_infonce_bound_bits=(math.log(128) - float(np.mean(ll))) / math.log(2), club=float(np.mean(est)),
                pair_auc=float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])))


def fit(P, cr, lams, mod, steps, lr_mult=1.0, record=KS):
    opt = torch.optim.Adam(cr.parameters(), lr=P.lr * lr_mult)
    curve = []
    if 0 in record:
        curve.append(dict(k=0, train_loss=None, **evaluate(P, cr.eval(), lams, mod)))
    for s in range(1, steps + 1):
        cr.train(); b = P.batch(); u, r = pooled(P, b, lams, mod)
        opt.zero_grad(); tl = TR.critic_backward(cr, u, r, 128)
        if P.clip:
            torch.nn.utils.clip_grad_norm_(cr.parameters(), P.clip)
        opt.step()
        if s in record:
            ev = evaluate(P, cr.eval(), lams, mod); curve.append(dict(k=s, train_loss=tl, gen_gap=ev["val_infonce"] - tl, **ev))
    return curve


def fresh_like(P, mod):
    torch.manual_seed(0)
    c = copy.deepcopy(P.crit[mod])
    for m in c.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    return c


# ------------------------------------------------------------------ gradients (section 7)
def flat(gs, ps):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gs)]).double().cpu()


def cosv(x, y):
    nx, ny = float(x.norm()), float(y.norm())
    return None if nx < 1e-20 or ny < 1e-20 else float(x @ y / (nx * ny))


def grad_compare(P, critics, mod, batches):
    """critics: {name: critic}; returns per point, per group: norms / RMS / ratio to SSL / cosines."""
    k = 1 if mod == "v" else 2
    out = {}
    for pn, lam in PTS.items():
        if lam[k] == 0:
            continue
        acc = {}
        for b in batches:
            u, r = P.ur(b, lam, mod)
            terms = {name: lam[k] * torch.clamp(cr.eval()(u, r.detach()), min=0.0) for name, cr in critics.items()}
            terms["ssl"] = P.ssl(b, lam, mod)
            for t, v in terms.items():
                for g, ps in P.G.items():
                    if not P.allowed[(mod, g)]:
                        continue
                    f = flat(torch.autograd.grad(v, ps, retain_graph=True, allow_unused=True), ps) / len(batches)
                    acc[(t, g)] = f if (t, g) not in acc else acc[(t, g)] + f
        rows = {}
        for g, ps in P.G.items():
            if not P.allowed[(mod, g)]:
                continue
            n = sum(p.numel() for p in ps); ssl = acc[("ssl", g)]; ref = acc.get(("C_conv", g))
            rows[g] = {name: dict(norm=float(acc[(name, g)].norm()), rms=float(acc[(name, g)].norm()) / math.sqrt(n),
                                  ratio_to_ssl=(P.beta * float(acc[(name, g)].norm()) / float(ssl.norm()) if float(ssl.norm()) > 1e-12 else None),
                                  ratio_to_ssl_beta1=(float(acc[(name, g)].norm()) / float(ssl.norm()) if float(ssl.norm()) > 1e-12 else None),
                                  cos_C_conv=cosv(acc[(name, g)], ref) if ref is not None else None,
                                  cos_A=cosv(acc[(name, g)], acc[("A", g)]) if ("A", g) in acc else None,
                                  cos_ssl=cosv(acc[(name, g)], ssl),
                                  nonzero=float(np.mean([float(acc[(name, g)][o:o + p.numel()].abs().max()) > 0 for o, p in
                                                         zip(np.cumsum([0] + [q.numel() for q in ps[:-1]]), ps)])))
                       for name in critics}
            rows[g]["ssl_norm"] = float(ssl.norm())
        out[pn] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["real", "trifeature"]); ap.add_argument("--dataset"); ap.add_argument("--model"); ap.add_argument("--seed", type=int)
    ap.add_argument("--run"); ap.add_argument("--which", default="cwes", help="Trifeature checkpoint (Exp40: final / epNNN)"); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    P = Real(a) if a.source == "real" else Trif(a)
    conv = 60 if a.small else 1000; mid = 20 if a.small else 300; few = 10 if a.small else 100
    rec = tuple(k for k in KS if k <= conv)
    res = dict(source=a.source, tag=P.tag, ckpt=P.d, beta=P.beta, critic_lr=P.lr, critic_clip=P.clip,
               original_critic_available={m: (m in P.original) for m in ("v", "t")}, modalities={})
    for mod in ("v", "t"):
        R = {}
        # pooled (as trained): A, B, C convergence
        R["pooled"] = {}
        if mod in P.original:
            R["pooled"]["A_then_B"] = fit(P, copy.deepcopy(P.original[mod]), GRID, mod, conv, record=rec)
        R["pooled"]["C_fresh"] = fit(P, fresh_like(P, mod), GRID, mod, conv, record=rec)
        # per preference: A (k = 0) and B to `few`, C to `mid`; and the pooled-converged critic scored at that preference
        Cconv = fresh_like(P, mod); fit(P, Cconv, GRID, mod, conv, record=())
        R["per_preference"] = {}
        for pn, lam in PTS.items():
            e = dict(C_fresh=fit(P, fresh_like(P, mod), [lam], mod, mid, record=tuple(k for k in KS if k <= mid)),
                     pooled_converged_at_this_pref=evaluate(P, Cconv.eval(), [lam], mod))
            if mod in P.original:
                e["A_then_B"] = fit(P, copy.deepcopy(P.original[mod]), [lam], mod, few, record=tuple(k for k in KS if k <= few))
            R["per_preference"][pn] = e
        # learning-rate diagnostic (pooled, fresh)
        R["lr"] = {str(m): fit(P, fresh_like(P, mod), GRID, mod, mid, lr_mult=m, record=tuple(k for k in KS if k <= mid)) for m in (0.1, 1.0, 3.0, 10.0)}
        # gradients from the different critics on 2 fixed training batches
        crits = {"C_conv": Cconv}
        for kk in (1, 10, 100):
            c = fresh_like(P, mod); fit(P, c, GRID, mod, min(kk, conv), record=()); crits[f"C_{kk}"] = c
        if mod in P.original:
            crits["A"] = copy.deepcopy(P.original[mod]); b_ = copy.deepcopy(P.original[mod]); fit(P, b_, GRID, mod, few, record=()); crits["B_100"] = b_
        batches = [P.batch() for _ in range(2)]
        if a.source == "trifeature":
            batches = [batches[-1]]                      # Trifeature: the mined-positive state belongs to the last drawn batch
        R["gradients"] = grad_compare(P, crits, mod, batches)
        res["modalities"][mod] = R
        print(f"  {P.tag} {mod} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{P.tag}.json"); res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w"))
    print("->", fp, flush=True)


if __name__ == "__main__":
    main()
